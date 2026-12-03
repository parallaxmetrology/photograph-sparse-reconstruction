# Learned from permitted training data versus fixed rules

Learned, per outer fold, from training exposure groups only (outer group excluded entirely):
- Template T: mean of the training walls' outcome fields.
- Photograph coefficients b (2): least squares of the training walls' mean-centred outcomes on their two standardised features.
- Kernel lengths (lx, ly): selected from the fixed grid lx in {8, 16, 24}, ly in {16, 32, 48} inches by lowest mean reconstruction RMSE of training walls from the layout's measured cells (location-only kriging).
Learned per evaluated surface from its own k measured values only:
- Bounded coefficients of D (template, [0,1]) and E (template and photograph, each [0,1]) by bounded least squares (bvls, tol 1e-12) on that surface's leave-one-out residuals.
- gamma from the k-1 rebuild procedure.
Fixed rules (no learning): ordinary kriging with anisotropic Gaussian correlation, relative nugget 1e-3, measured points exact; farthest-point layout from the cell nearest the centroid (A); equal weights; ordinary (unweighted) calibration; gamma = clip(sum e q / sum q^2, 0, 1), 0 if sum q^2 < 1e-12; photograph features ln(R/B) and -log10(luminance) of the median colour of the 8 in. piece window, standardised within the surface (third feature unused); registration: cropped sheet resampled to 796 x 1564 px (16 px/in.), offset 0.875 in.; scoring on unmeasured cells, equal-group mean. Mass-loss coefficients (b, T) are not transferred to a different physical outcome.
