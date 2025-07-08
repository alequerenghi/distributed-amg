using NVTX
NVTX.@annotate normalized_residuals(A, x, b) = norm(A'*x - b) / norm(b)
AMG_normalized_residuals(AMG) = normalized_residuals(AMG.levels[1].A, AMG.levels[1].x, AMG.levels[1].b)
