import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Kernel
from sklearn.preprocessing import StandardScaler
from typing import Union, List, Optional
from scipy.stats import norm


class GPMoE:
    """
    A mixture of local Gaussian Processes partitioned along a single feature axis.

    Experts are defined by evenly spaced centroids along the chosen feature.
    Overlapping experts are controlled by `window_width`. Predictions combine
    local GP outputs via partition-of-unity (POU) weighting using truncated
    Gaussian densities, following GPSat section 1.4.1.

    Parameters
    ----------
    n_experts : int
        Number of local GP experts. Boundary centroids are excluded from GP
        training, so exactly n_experts GPs are fitted at interior centroid
        positions.
    window_width : float
        Width of each expert's region in units of the partition feature as
        passed in X. A point is assigned to an expert if it falls within
        [centroid - window_width/2, centroid + window_width/2].
    partition_feature : Union[str, int]
        Column name (str) or column index (int) of the feature to partition on.
    kernel : Kernel
        sklearn kernel object passed directly to each GaussianProcessRegressor.
        The same kernel definition is used for all experts.
    domain : tuple of (float, float), optional
        (lower, upper) bounds of the partition feature in units of the
        partition feature as passed in X. Centroids are placed evenly across
        this range, so test points anywhere within the domain are covered by
        at least one expert. If None, the centroid range is set to the
        training data's feature min/max, which can leave out-of-sample test
        points uncovered.
    sigma_frac : float, optional (default=1/3)
        Gaussian std of the POU weights as a fraction of the truncation radius,
        where the radius is fixed at half the window width. Following GPSat,
        1/3 places ~99% of the Gaussian mass inside the radius.
    n_restarts_optimizer : int, optional (default=5)
        Number of optimizer restarts for hyperparameter fitting in each local GP.
    normalize_y : bool, optional (default=True)
        Whether each local GP normalizes its target values during fitting.
    verbose : bool, optional (default=True)
        Whether to print fitting progress and warnings. Set to False to suppress
        all output, e.g. during hyperparameter search loops.
    """

    def __init__(
        self,
        n_experts            : int,
        window_width         : float,
        partition_feature    : Union[str, int],
        kernel               : Kernel,
        n_restarts_optimizer : int            = 5,
        normalize_y          : bool           = True,
        verbose              : bool           = True,
        domain               : Optional[tuple] = None,
        sigma_frac           : float          = 1/3,
    ):
        if sigma_frac <= 0:
            raise ValueError(f"sigma_frac must be > 0, got {sigma_frac}")

        self._tol                  = 1e-9
        self.n_experts             = n_experts
        self.window_width          = window_width
        self.partition_feature     = partition_feature
        self.kernel                = kernel
        self.n_restarts_optimizer  = n_restarts_optimizer
        self.normalize_y           = normalize_y
        self.verbose               = verbose
        self.domain                = domain
        self.sigma_frac            = sigma_frac

        # Set during fit
        self.scaler_              : Optional[StandardScaler] = None
        self.centroids_           : Optional[np.ndarray]     = None
        self.interior_centroids_  : Optional[np.ndarray]     = None
        self.gp_models_           : Optional[List]           = None
        self.feature_idx_         : Optional[int]            = None
        self.feature_col_         : Optional[Union[str,int]] = None
        self.train_columns_       : Optional[List[str]]      = None
        self.window_width_scaled_ : Optional[float]          = None

    # ── Internal Helpers ────────────────────────────────────────────────────

    def _resolve_feature_idx(self, X: Union[pd.DataFrame, np.ndarray]):
        """Resolve partition feature to a column index."""
        if isinstance(X, pd.DataFrame):
            if isinstance(self.partition_feature, str):
                return list(X.columns).index(self.partition_feature), self.partition_feature
            else:
                return self.partition_feature, X.columns[self.partition_feature]
        else:
            return self.partition_feature, self.partition_feature

    def _get_partition_values(self, X_scaled: np.ndarray) -> np.ndarray:
        """Extract the partition feature column from scaled array."""
        return X_scaled[:, self.feature_idx_]

    def _compute_centroids(self, feat_min: float, feat_max: float) -> np.ndarray:
        """
        Evenly space n_experts + 2 centroids across the feature range.
        The first and last are boundary sentinels excluded from GP training.
        """
        return np.linspace(feat_min, feat_max, self.n_experts + 2)

    def _check_coverage(self, feat_min: float, feat_max: float) -> None:
        """
        Validate that expert windows provide full, gap-free coverage of the domain.

        All comparisons are in standardized (StandardScaler) units. Raises ValueError if:
          - Expert 0's window does not reach feat_min (lower bound uncovered)
          - Expert n_experts-1's window does not reach feat_max (upper bound uncovered)
          - Any adjacent pair of experts has a gap between their windows
        """
        half = self.window_width_scaled_ / 2.0

        lower_edge = self.interior_centroids_[0] - half
        if lower_edge > feat_min + self._tol:
            raise ValueError(
                f"Expert 0's window (lower edge {lower_edge:.4f}) does not reach "
                f"the domain lower bound ({feat_min:.4f}) in standardized (StandardScaler) units. "
                f"Decrease n_experts or increase window_width."
            )

        upper_edge = self.interior_centroids_[-1] + half
        if upper_edge < feat_max - self._tol:
            raise ValueError(
                f"Expert {self.n_experts - 1}'s window (upper edge {upper_edge:.4f}) does not "
                f"reach the domain upper bound ({feat_max:.4f}) in standardized (StandardScaler) units. "
                f"Decrease n_experts or increase window_width."
            )

        for e in range(self.n_experts - 1):
            right_edge = self.interior_centroids_[e]     + half
            left_edge  = self.interior_centroids_[e + 1] - half
            if right_edge < left_edge - self._tol:
                raise ValueError(
                    f"Gap between Expert {e} and Expert {e + 1}: "
                    f"right edge {right_edge:.4f} < left edge {left_edge:.4f} "
                    f"in standardized (StandardScaler) units. "
                    f"Decrease n_experts or increase window_width."
                )

    def _check_domain(self, X_arr: np.ndarray, context: str) -> None:
        """
        Raise ValueError if any partition-feature value falls outside self.domain.

        Operates on values in the original units of X so that unit mismatches
        are caught immediately rather than producing silent NaNs downstream.

        Parameters
        ----------
        X_arr : np.ndarray, shape (n_points, n_features)
            Raw (unscaled) input array.
        context : str
            'fit' or 'predict', used in the error message.
        """
        feat_raw   = X_arr[:, self.feature_idx_]
        lo, hi     = self.domain
        out_of_bounds = (feat_raw < lo) | (feat_raw > hi)
        if out_of_bounds.any():
            n_bad = out_of_bounds.sum()
            raise ValueError(
                f"{context}(): {n_bad} point(s) have partition feature "
                f"'{self.feature_col_}' outside the domain [{lo}, {hi}]. "
                f"Check that inputs are in the same units as `domain`."
            )

    def _assign_points(self, feat_vals: np.ndarray) -> List[np.ndarray]:
        """
        Assign points to experts based on window_width_scaled_.
        A point is assigned to expert e if it falls within
        [centroid_e - half_width, centroid_e + half_width].

        Parameters
        ----------
        feat_vals : np.ndarray, shape (n_points,)
            Scaled partition feature values.

        Returns
        -------
        assignments : list of bool arrays, length n_experts
            Each entry is a boolean mask of shape (n_points,).
        """
        assignments = []
        for c in self.interior_centroids_:
            in_window = np.abs(feat_vals - c) <= self.window_width_scaled_ / 2.0 + self._tol
            assignments.append(in_window)
        return assignments

    def _compute_distances(self, partition_feat_vals: np.ndarray) -> np.ndarray:
        """
        Compute distances from each test point to each expert's centroid.
        Points outside the expert's region are set to 1e9.

        Parameters
        ----------
        partition_feat_vals : np.ndarray, shape (n_test,)

        Returns
        -------
        dists : np.ndarray, shape (n_test, n_experts)
        """
        dists = np.abs(partition_feat_vals[:, None] - self.interior_centroids_[None, :])
        dists[dists > self.window_width_scaled_ / 2 + self._tol] = 1e9

        outside_mask = (dists == 1e9).all(axis=1)
        if self.verbose and outside_mask.any():
            print(f"Warning: {outside_mask.sum()} test points fall outside all expert windows; "
                  f"predictions for these points will be NaN.")

        return dists

    def _partition_of_unity_weights(
        self,
        dists  : np.ndarray,
        radius : float,
        sigma  : float,
    ) -> np.ndarray:
        """
        Compute partition-of-unity weights using truncated Gaussian densities
        centered at each interior centroid, following GPSat section 1.4.1.
        Distances are computed along the partition feature only (1D).

        Parameters
        ----------
        dists : np.ndarray, shape (n_points, n_experts)
            Absolute distances from each test point to each expert's centroid
            along the partition feature (already computed by _compute_distances).
        radius : float
            Truncation radius in standardized (StandardScaler) units. Points
            beyond this distance receive zero weight for that expert.
        sigma : float
            Standard deviation of the truncated Gaussian density.

        Returns
        -------
        weights : np.ndarray, shape (n_points, n_experts)
            Each row sums to 1.
        """
        # evaluate Gaussian PDF at each distance — shape (n_points, n_experts)
        weights = norm.pdf(dists, loc=0.0, scale=sigma)
    
        # hard truncation: zero weight outside radius
        weights[dists > radius + self._tol] = 0.0
    
        # normalize rows to sum to 1
        row_sums = weights.sum(axis=1, keepdims=True)
    
        # guard against test points outside all experts (all weights zero)
        row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
    
        return weights / row_sums

    # ── Public API ──────────────────────────────────────────────────────────

    def fit(
        self,
        X : Union[pd.DataFrame, np.ndarray],
        Z : np.ndarray,
    ) -> "GPMoE":
        """
        Fit local GPs on partitioned experts.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray], shape (n_train, n_features)
            Training input features.
        Z : np.ndarray, shape (n_train,)
            Training targets.

        Returns
        -------
        self : GPMoE
        """
        if isinstance(X, pd.DataFrame):
            self.train_columns_ = list(X.columns)
            X_arr = X.values.astype(np.float64)
        else:
            X_arr = np.array(X, dtype=np.float64)

        Z_arr = np.array(Z, dtype=np.float64).squeeze()

        self.feature_idx_, self.feature_col_ = self._resolve_feature_idx(X)

        if self.domain is not None:
            self._check_domain(X_arr, "fit")

        self.scaler_ = StandardScaler()
        X_scaled     = self.scaler_.fit_transform(X_arr)

        feat_std                  = self.scaler_.scale_[self.feature_idx_]
        self.window_width_scaled_ = self.window_width / feat_std

        feat_vals = self._get_partition_values(X_scaled)

        if self.domain is not None:
            feat_mean = self.scaler_.mean_[self.feature_idx_]
            feat_min  = (self.domain[0] - feat_mean) / feat_std
            feat_max  = (self.domain[1] - feat_mean) / feat_std
        else:
            feat_min, feat_max = feat_vals.min(), feat_vals.max()

        self.centroids_          = self._compute_centroids(feat_min, feat_max)
        self.interior_centroids_ = self.centroids_[1:-1]

        self._check_coverage(feat_min, feat_max)

        assignments = self._assign_points(feat_vals)

        if self.verbose:
            print(f"Partition feature : '{self.feature_col_}' (index {self.feature_idx_})")
            print(f"Expert width      : {self.window_width_scaled_:.4f} (standardized units)")
            print(f"\nTraining points per expert:")

        self.gp_models_ = []
        for w in range(self.n_experts):
            idx = assignments[w]
            n_w = idx.sum()

            if self.verbose:
                print(f"  Expert {w} (centroid={self.interior_centroids_[w]:.3f}): {n_w} points")

            if n_w == 0:
                raise ValueError(
                    f"Expert {w} has no training points. "
                    f"Try reducing n_experts or increasing window_width."
                )

            gp = GaussianProcessRegressor(
                kernel               = self.kernel,
                n_restarts_optimizer = self.n_restarts_optimizer,
                normalize_y          = self.normalize_y,
            )
            gp.fit(X_scaled[idx], Z_arr[idx])
            self.gp_models_.append(gp)

            if self.verbose:
                print(f"            fitted kernel: {gp.kernel_}")

        return self

    def predict(
        self,
        X          : Union[pd.DataFrame, np.ndarray],
        return_std : bool            = False,
        sigma_frac : Optional[float] = None,
    ) -> Union[np.ndarray, tuple]:
        """
        Predict at new locations using partition-of-unity (POU) weighting.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray], shape (n_test, n_features)
            Test input features.
        return_std : bool, optional (default=False)
            If True, also return posterior standard deviation.
        sigma_frac : float, optional
            Override for the POU Gaussian std as a fraction of the truncation
            radius. If None, uses self.sigma_frac. Allows comparing different
            sigma_frac values on a single fitted model without refitting.

        Returns
        -------
        mean : np.ndarray, shape (n_test,)
        std  : np.ndarray, shape (n_test,)  — only if return_std=True
        """
        if self.gp_models_ is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        if isinstance(X, pd.DataFrame):
            if self.train_columns_ is not None:
                X = X[self.train_columns_]
            X_arr = X.values.astype(np.float64)
        else:
            X_arr = np.array(X, dtype=np.float64)

        if self.domain is not None:
            self._check_domain(X_arr, "predict")

        X_scaled            = self.scaler_.transform(X_arr)
        partition_feat_vals = self._get_partition_values(X_scaled)
        dists               = self._compute_distances(partition_feat_vals)

        frac = sigma_frac if sigma_frac is not None else self.sigma_frac
        if frac <= 0:
            raise ValueError(f"sigma_frac must be > 0, got {frac}")
        radius = self.window_width_scaled_ / 2.0
        sigma  = frac * radius
        weights = self._partition_of_unity_weights(dists, radius, sigma)

        return self._predict_pou(X_scaled, partition_feat_vals, weights, return_std)

    def _predict_pou(
        self,
        X_scaled            : np.ndarray,
        partition_feat_vals : np.ndarray,
        weights             : np.ndarray,
        return_std          : bool,
    ) -> Union[np.ndarray, tuple]:
        """
        Combine local GP predictions using POU weights via the law of total variance.
        """
        n_test           = len(X_scaled)
        test_assignments = self._assign_points(partition_feat_vals)

        all_means = np.full((n_test, len(self.gp_models_)), np.nan)
        if return_std:
            all_stdev = np.full((n_test, len(self.gp_models_)), np.nan)

        for w, gp in enumerate(self.gp_models_):
            assignments_here = test_assignments[w]
            if not assignments_here.any():
                continue
            X_subset = X_scaled[assignments_here]
            if return_std:
                mu, sigma_gp                   = gp.predict(X_subset, return_std=True)
                all_stdev[assignments_here, w] = sigma_gp
            else:
                mu = gp.predict(X_subset, return_std=False)
            all_means[assignments_here, w] = mu

        outside_mask = ~(weights > 0).any(axis=1)

        all_means[np.isnan(all_means)] = 0

        combined_mean = (weights * all_means).sum(axis=1)
        combined_mean[outside_mask] = np.nan

        if return_std:
            all_stdev[np.isnan(all_stdev)] = 0
            combined_var = (
                weights * (all_stdev**2 + (all_means - combined_mean[:, None]) ** 2)
            ).sum(axis=1)
            combined_var[outside_mask] = np.nan
            return combined_mean, np.sqrt(combined_var)
        return combined_mean

    def score(
        self,
        X          : Union[pd.DataFrame, np.ndarray],
        Z          : np.ndarray,
        sigma_frac : Optional[float] = None,
    ) -> float:
        """
        R² score on validation data.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray]
            Validation input features.
        Z : np.ndarray
            Validation targets.
        sigma_frac : float, optional
            Override for POU sigma_frac, passed through to predict().

        Returns
        -------
        r2 : float
        """
        Z_arr  = np.array(Z, dtype=np.float64).squeeze()
        Z_pred = self.predict(X, sigma_frac=sigma_frac)
        ss_res = ((Z_arr - Z_pred) ** 2).sum()
        ss_tot = ((Z_arr - Z_arr.mean()) ** 2).sum()
        return 1.0 - ss_res / ss_tot

    def mse(
        self,
        X          : Union[pd.DataFrame, np.ndarray],
        Z          : np.ndarray,
        sigma_frac : Optional[float] = None,
    ) -> float:
        """
        Mean Squared Error on validation data.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray]
            Validation input features.
        Z : np.ndarray
            Validation targets.
        sigma_frac : float, optional
            Override for POU sigma_frac, passed through to predict().

        Returns
        -------
        mse : float
        """
        Z_arr  = np.array(Z, dtype=np.float64).squeeze()
        Z_pred = self.predict(X, sigma_frac=sigma_frac)
        return np.mean((Z_arr - Z_pred) ** 2)

    def crps(
        self,
        X          : Union[pd.DataFrame, np.ndarray],
        Z          : np.ndarray,
        sigma_frac : Optional[float] = None,
    ) -> float:
        """
        Mean Continuous Ranked Probability Score on validation data.
        Lower is better. Rewards calibrated uncertainty estimates.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray]
            Validation input features.
        Z : np.ndarray
            Validation targets.
        sigma_frac : float, optional
            Override for POU sigma_frac, passed through to predict().

        Returns
        -------
        crps : float
        """
        Z_arr        = np.array(Z, dtype=np.float64).squeeze()
        mu, sigma    = self.predict(X, return_std=True, sigma_frac=sigma_frac)
    
        # standardized anomaly
        z            = (Z_arr - mu) / (sigma + 1e-12)
    
        crps_vals    = sigma * (
            z * (2 * norm.cdf(z) - 1)
            + 2 * norm.pdf(z)
            - 1 / np.sqrt(np.pi)
        )
        return np.mean(crps_vals)
