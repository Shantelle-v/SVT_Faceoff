function [damagedImage, mask] = missingpixels(originalImage, missingRate)
% MISSINGPIXELS
% Randomly removes a specified percentage of pixels
% from a grayscale facial image.
%
% INPUT:
% originalImage - Original grayscale image matrix
% missingRate   - Percentage of pixels to remove (0-100)
%
% OUTPUT:
% damagedImage  - Image with missing pixels set to zero
% mask          - 1 = observed, 0 = missing


% Validate the requested missing-pixel percentage.
if ~isscalar(missingRate) || ~isfinite(missingRate) || ...
        missingRate < 0 || missingRate > 100
    error('Missing rate must be a finite scalar between 0 and 100.');
end

originalImage = double(originalImage);    % Validate the requested missing-pixel percentage

[m,n] = size(originalImage);              % Determine the image dimensions and total number of pixels
totalPixels = numel(originalImage);

numberMissing = round((missingRate/100)*totalPixels);      % Calculate the number of pixels to remove

mask = true(m,n);                         % Initialize the mask: all pixels are initially observed

randomPositions = randperm(totalPixels, numberMissing);    % Randomly select unique pixel positions to be removed
mask(randomPositions) = false;

damagedImage = originalImage;             % Replace missing pixel values with zero
damagedImage(~mask) = 0;
end