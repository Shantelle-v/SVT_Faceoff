
function [X, info] = svt_inpaint(M, Omega, tau, delta, maxIter, tol)
% SVT_INPAINT
% Reconstructs missing pixels in a grayscale image using
% Singular Value Thresholding (SVT).
%
% INPUTS:
%   M       - Image matrix with missing pixels replaced by zero
%   Omega   - Logical mask (true = observed, false = missing)
%   tau     - Singular value thresholding parameter
%   delta   - Step size (0 < delta < 2)
%   maxIter - Maximum number of iterations
%   tol     - Convergence tolerance
%
% OUTPUTS:
%   X       - Reconstructed image
%   info    - Information about the iterations

% Check input dimensions
if ~isequal(size(M), size(Omega))
    error('Image and mask must have the same dimensions.');
end

if any(~isfinite(M(:)))
    error('Image matrix must contain finite values.');
end

if ~islogical(Omega)
    error('Omega must be a logical mask.');
end

if ~any(Omega(:))
    error('At least one pixel must be observed.');
end

if tau <= 0
    error('Tau must be positive.');
end

if delta <= 0 || delta >= 2
    error('Delta must satisfy 0 < delta < 2.');
end

% Initialize the auxiliary matrix
Y = zeros(size(M));

% Initialize reconstructed image
X = zeros(size(M));

% Store convergence information
errors = zeros(maxIter, 1);

% Norm of observed pixel values
observedNorm = norm(M(Omega));

% Main SVT iteration
for k = 1:maxIter

    % STEP 1: Singular Value Decomposition
    [U, S, V] = svd(Y, 'econ');

    % STEP 2: Singular Value Thresholding
    singularValues = diag(S);

    thresholdedValues = max(singularValues - tau, 0);

    % Reconstruct the low-rank matrix
    Xnew = U * diag(thresholdedValues) * V';

    % STEP 3: Update the auxiliary matrix
    residual = zeros(size(M));

    % Calculate errors only at observed pixels
    residual(Omega) = M(Omega) - Xnew(Omega);

    % STEP 4: Check convergence
    relativeError = norm(residual, 'fro') / ...
                    max(observedNorm, eps);

    errors(k) = relativeError;

    X = Xnew;

    
    if relativeError < tol
        break;
    end

    % STEP 5: Update auxiliary matrix
    Y = Y + delta * residual;

end

% Preserve the original observed pixel values exactly
X(Omega) = M(Omega);

% Store iteration information
info.iterations = k;
info.converged = (relativeError < tol);
info.errors = errors(1:k);
info.finalError = relativeError;

end
