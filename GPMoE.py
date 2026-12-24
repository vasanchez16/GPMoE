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

    Windows are defined by evenly spaced centroids along the chosen feature.
    Overlapping windows are controlled by `window_width`. Predictions are
    either a soft weighted combination of all local GPs (weighted by distance to
    each window centroid) or a hard assignment to the nearest centroid GP.

    Parameters
    ----------
    n_windows : int
        Number of windows (centroids) to partition the feature range into.
        Boundary centroids are excluded from GP training, so the effective
        number of GPs is n_windows, placed at interior centroid positions.
    window_width : float
        Width of each window in the raw (unscaled) units of the partition feature.
        A point is assigned to a window if it falls within
        [centroid - window_width/2, centroid + window_width/2].
    partition_feature : Union[str, int]
        Column name (str) or column index (int) of the feature to partition on.
    kernel : Kernel
        sklearn kernel object passed directly to each GaussianProcessRegressor.
        The same kernel definition is used for all windows.
    n_restarts_optimizer : int, optional (default=5)
        Number of optimizer restarts for hyperparameter fitting in each local GP.
    temperature : float, optional (default=1.0)
        Softmax temperature for centroid distance weighting in 'weighted' prediction.
        Lower values produce sharper assignment (closer to hard nearest-centroid);
        higher values produce smoother blending across all windows.
    normalize_y : bool, optional (default=True)
        Whether each local GP normalizes its target values during fitting.
    verbose : bool, optional (default=True)
        Whether to print fitting progress and warnings. Set to False to suppress
        all output, e.g. during hyperparameter search loops.
    """

    def __init__(
        self,
        n_windows            : int,
        window_width         : float,
        partition_feature    : Union[str, int],
        kernel               : Kernel,
        n_restarts_optimizer : int   = 5,
        temperature          : float = 1.0,
        normalize_y          : bool  = True,
        verbose              : bool  = True,
    ):
        self.n_windows             = n_windows
        self.window_width          = window_width
        self.partition_feature     = partition_feature
        self.kernel                = kernel
        self.n_restarts_optimizer  = n_restarts_optimizer
        self.temperature           = temperature
        self.normalize_y           = normalize_y
        self.verbose               = verbose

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
        Evenly space n_windows + 2 centroids across the feature range.
        The first and last are boundary sentinels excluded from GP training.
        """
        return np.linspace(feat_min, feat_max, self.n_windows + 2)

    def _softmax_weights(self, dists: np.ndarray) -> np.ndarray:
        """
        Convert 1D distances (along partition feature) to soft weights.

        Parameters
        ----------
        dists : np.ndarray, shape (n_points, n_windows)

        Returns
        -------
        weights : np.ndarray, shape (n_points, n_windows)
            Each row sums to 1.
        """
        scores = -dists / (self.temperature + 1e-12)
        scores -= scores.max(axis=1, keepdims=True)
        exp_s   = np.exp(scores)
        return exp_s / exp_s.sum(axis=1, keepdims=True)

    def _assign_points(self, feat_vals: np.ndarray) -> List[np.ndarray]:
        """
        Assign points to windows based on window_width_scaled_.
        A point is included in window w if it falls within
        [centroid_w - half_width, centroid_w + half_width].

        Parameters
        ----------
        feat_vals : np.ndarray, shape (n_points,)
            Scaled partition feature values.

        Returns
        -------
        assignments : list of bool arrays, length n_windows
            Each entry is a boolean mask of shape (n_points,).
        """
        assignments = []
        for c in self.interior_centroids_:
            in_window = np.abs(feat_vals - c) <= self.window_width_scaled_ / 2.0
            assignments.append(in_window)
        return assignments

    def _compute_distances(self, partition_feat_vals: np.ndarray) -> np.ndarray:
        """
        Compute distances from each test point to each interior centroid.
        Points outside their window are set to 1e9.

        Parameters
        ----------
        partition_feat_vals : np.ndarray, shape (n_test,)

        Returns
        -------
        dists : np.ndarray, shape (n_test, n_windows)
        """
        dists = np.abs(partition_feat_vals[:, None] - self.interior_centroids_[None, :])
        dists[dists > (self.window_width_scaled_ / 2)] = 1e9

        outside_mask = (dists == 1e9).all(axis=1)
        if self.verbose and outside_mask.any():
            print(f"Warning: {outside_mask.sum()} test points fall outside all windows.")

        return dists

    def _partition_of_unity_weights(
        self,
        dists  : np.ndarray,
        radius : Optional[float] = None,
        sigma  : Optional[float] = None,
    ) -> np.ndarray:
        """
        Compute partition-of-unity weights using truncated Gaussian densities
        centered at each interior centroid, following GPSat section 1.4.1.
        Distances are computed along the partition feature only (1D).
    
        Parameters
        ----------
        dists : np.ndarray, shape (n_points, n_windows)
            Absolute distances from each test point to each interior centroid
            along the partition feature (already computed by _compute_distances).
        radius : float, optional
            Truncation radius in normalized feature units. Points beyond this
            distance from a centroid receive zero weight for that expert.
            Defaults to window_width_scaled_ / 2.
        sigma : float, optional
            Standard deviation of the truncated Gaussian density.
            Defaults to radius / 3, following GPSat recommendation that
            ~99% of mass falls inside the radius.
    
        Returns
        -------
        weights : np.ndarray, shape (n_points, n_windows)
            Each row sums to 1.
        """
        if radius is None:
            radius = self.window_width_scaled_ / 2.0
        if sigma is None:
            sigma = radius / 3.0
    
        # evaluate Gaussian PDF at each distance — shape (n_points, n_windows)
        weights = norm.pdf(dists, loc=0.0, scale=sigma)
    
        # hard truncation: zero weight outside radius
        weights[dists > radius] = 0.0
    
        # normalize rows to sum to 1
        row_sums = weights.sum(axis=1, keepdims=True)
    
        # guard against test points outside all windows (all weights zero)
        row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
    
        return weights / row_sums

    # ── Public API ──────────────────────────────────────────────────────────

    def fit(
        self,
        X : Union[pd.DataFrame, np.ndarray],
        Z : np.ndarray,
    ) -> "GPMoE":
        """
        Fit local GPs on partitioned windows.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray], shape (n_train, n_features)
            Training input features.
        Z : np.ndarray, shape (n_train,)
            Training targets.

        Returns
        -------
        self : SlidingWindowGP
        """
        if isinstance(X, pd.DataFrame):
            self.train_columns_ = list(X.columns)
            X_arr = X.values.astype(np.float64)
        else:
            X_arr = np.array(X, dtype=np.float64)

        Z_arr = np.array(Z, dtype=np.float64).squeeze()

        self.feature_idx_, self.feature_col_ = self._resolve_feature_idx(X)

        self.scaler_ = StandardScaler()
        X_scaled     = self.scaler_.fit_transform(X_arr)

        feat_std                  = self.scaler_.scale_[self.feature_idx_]
        self.window_width_scaled_ = self.window_width / feat_std

        feat_vals              = self._get_partition_values(X_scaled)
        feat_min, feat_max     = feat_vals.min(), feat_vals.max()

        self.centroids_          = self._compute_centroids(feat_min, feat_max)
        self.interior_centroids_ = self.centroids_[1:-1]

        assignments = self._assign_points(feat_vals)

        if self.verbose:
            print(f"Partition feature : '{self.feature_col_}' (index {self.feature_idx_})")
            print(f"Window width      : {self.window_width_scaled_:.4f} (normalized scale)")
            print(f"\nTraining points per window:")

        self.gp_models_ = []
        for w in range(self.n_windows):
            idx = assignments[w]
            n_w = idx.sum()

            if self.verbose:
                print(f"  Window {w} (centroid={self.interior_centroids_[w]:.3f}): {n_w} points")

            if n_w == 0:
                raise ValueError(
                    f"Window {w} has no training points. "
                    f"Try reducing n_windows or increasing window_width."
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
        return_std : bool          = False,
        method     : str           = "weighted",
        radius     : Optional[float] = None,
        sigma      : Optional[float] = None,
    ) -> Union[np.ndarray, tuple]:
        """
        Predict at new locations.
    
        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray], shape (n_test, n_features)
            Test input features.
        return_std : bool, optional (default=False)
            If True, also return posterior standard deviation.
        method : str, optional (default='weighted')
            'weighted' — soft weighted combination via softmax of distances.
            'nearest'  — hard assignment to the single nearest centroid GP.
            'pou'      — partition-of-unity via truncated Gaussian densities
                         along the partition feature (GPSat SI section 1.4.1).
        radius : float, optional
            Truncation radius for 'pou' method in normalized feature units.
            Defaults to window_width_scaled_ / 2.
        sigma : float, optional
            Gaussian std for 'pou' method. Defaults to radius / 3.
    
        Returns
        -------
        mean : np.ndarray, shape (n_test,)
        std  : np.ndarray, shape (n_test,)  — only if return_std=True
        """
        if self.gp_models_ is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        if method not in ("weighted", "nearest", "pou"):
            raise ValueError(f"method must be 'weighted', 'nearest', or 'pou', got '{method}'")
    
        if isinstance(X, pd.DataFrame):
            if self.train_columns_ is not None:
                X = X[self.train_columns_]
            X_arr = X.values.astype(np.float64)
        else:
            X_arr = np.array(X, dtype=np.float64)
    
        X_scaled            = self.scaler_.transform(X_arr)
        partition_feat_vals = self._get_partition_values(X_scaled)
        dists               = self._compute_distances(partition_feat_vals)
    
        if method == "nearest":
            return self._predict_nearest(X_scaled, dists, return_std)
        elif method == "pou":
            weights = self._partition_of_unity_weights(dists, radius, sigma)
            return self._predict_weighted(X_scaled, partition_feat_vals, dists,
                                          return_std, weights=weights)
        else:
            return self._predict_weighted(X_scaled, partition_feat_vals, dists, return_std)

    def _predict_weighted(
        self,
        X_scaled            : np.ndarray,
        partition_feat_vals : np.ndarray,
        dists               : np.ndarray,
        return_std          : bool,
        weights             : Optional[np.ndarray] = None,
    ) -> Union[np.ndarray, tuple]:
        """
        Soft weighted combination of all local GPs.
        If weights is None, computes softmax weights from dists.
        """
        n_test           = len(X_scaled)
        test_assignments = self._assign_points(partition_feat_vals)
    
        all_means = np.full((n_test, len(self.gp_models_)), np.nan)
        all_stdev = np.full((n_test, len(self.gp_models_)), np.nan)
    
        for w, gp in enumerate(self.gp_models_):
            assignments_here               = test_assignments[w]
            X_subset                       = X_scaled[assignments_here]
            mu, sigma_gp                   = gp.predict(X_subset, return_std=True)
            all_means[assignments_here, w] = mu
            all_stdev[assignments_here, w] = sigma_gp
    
        if weights is None:
            weights = self._softmax_weights(dists)
    
        all_means[np.isnan(all_means)] = 0
        all_stdev[np.isnan(all_stdev)] = 0
    
        combined_mean = (weights * all_means).sum(axis=1)
        combined_var  = (
            weights * (all_stdev**2 + (all_means - combined_mean[:, None]) ** 2)
        ).sum(axis=1)
    
        if return_std:
            return combined_mean, np.sqrt(combined_var)
        return combined_mean

    def _predict_nearest(
        self,
        X_scaled   : np.ndarray,
        dists      : np.ndarray,
        return_std : bool,
    ) -> Union[np.ndarray, tuple]:
        """Hard assignment — predict using only the nearest centroid's GP."""
        n_test        = len(X_scaled)
        nearest_w     = dists.argmin(axis=1)

        combined_mean = np.zeros(n_test)
        combined_std  = np.zeros(n_test)

        for w, gp in enumerate(self.gp_models_):
            mask = nearest_w == w
            if not mask.any():
                continue
            mu, sigma           = gp.predict(X_scaled[mask], return_std=True)
            combined_mean[mask] = mu
            combined_std[mask]  = sigma

        if return_std:
            return combined_mean, combined_std
        return combined_mean

    def score(
        self,
        X      : Union[pd.DataFrame, np.ndarray],
        Z      : np.ndarray,
        method : str = "weighted",
    ) -> float:
        """
        R² score on validation data.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray]
            Validation input features.
        Z : np.ndarray
            Validation targets.
        method : str, optional (default='weighted')
            'weighted', 'nearest', or 'pou' — passed through to predict().

        Returns
        -------
        r2 : float
        """
        Z_arr  = np.array(Z, dtype=np.float64).squeeze()
        Z_pred = self.predict(X, method=method)
        ss_res = ((Z_arr - Z_pred) ** 2).sum()
        ss_tot = ((Z_arr - Z_arr.mean()) ** 2).sum()
        return 1.0 - ss_res / ss_tot

    def mse(
        self,
        X      : Union[pd.DataFrame, np.ndarray],
        Z      : np.ndarray,
        method : str = "weighted",
    ) -> float:
        """
        Mean Squared Error on validation data.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray]
            Validation input features.
        Z : np.ndarray
            Validation targets.
        method : str, optional (default='weighted')
            'weighted', 'nearest', or 'pou' — passed through to predict().

        Returns
        -------
        mse : float
        """
        Z_arr  = np.array(Z, dtype=np.float64).squeeze()
        Z_pred = self.predict(X, method=method)
        return np.mean((Z_arr - Z_pred) ** 2)


    def crps(
        self,
        X      : Union[pd.DataFrame, np.ndarray],
        Z      : np.ndarray,
        method : str = "weighted",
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
        method : str, optional (default='weighted')
            'weighted', 'nearest', or 'pou' — passed through to predict().
    
        Returns
        -------
        crps : float
        """
        Z_arr        = np.array(Z, dtype=np.float64).squeeze()
        mu, sigma    = self.predict(X, return_std=True, method=method)
    
        # standardized anomaly
        z            = (Z_arr - mu) / (sigma + 1e-12)
    
        crps_vals    = sigma * (
            z * (2 * norm.cdf(z) - 1)
            + 2 * norm.pdf(z)
            - 1 / np.sqrt(np.pi)
        )
        return np.mean(crps_vals)
