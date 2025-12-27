class AFETransformer:
    def __init__(
        self,
        k=40,
        task_type="classification",
        max_depth=3,
        use_polynomial=True,
        poly_degree=2,
        use_binning=False,
        n_bins=5,
        use_target_encoding=False
    ):
        self.k = k
        self.task_type = task_type
        self.max_depth = max_depth

        # New feature flags
        self.use_polynomial = use_polynomial
        self.poly_degree = poly_degree
        self.use_binning = use_binning
        self.n_bins = n_bins
        self.use_target_encoding = use_target_encoding

        # Internal objects
        self.poly = None
        self.selected_features = None
