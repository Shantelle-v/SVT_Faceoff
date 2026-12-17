% TEST_MISSINGPIXELS
% Tests missing-pixel removal at 10%, 30%, and 50%.

clear;
clc;
close all;

rng(1); % Makes the random selections reproducible.

% Load and reshape the original face.
x = loadface(4,3);
originalImage = reshape(x, [112,92]);

missingRates = [10, 30, 50];

figure;

for k = 1:length(missingRates)

    rate = missingRates(k);

    [damagedImage, mask] = missingpixels(originalImage, rate);

    totalPixels = numel(originalImage);
    expectedMissing = round((rate/100)*totalPixels);

    actualMissing = sum(~mask(:));
    actualObserved = sum(mask(:));

    % Verify the function's output.
    assert(actualMissing == expectedMissing);
    assert(actualMissing + actualObserved == totalPixels);
    assert(all(damagedImage(~mask) == 0));
    assert(isequal(damagedImage(mask), originalImage(mask)));

    % Display the damaged image.
    subplot(1,3,k);
    imshow(damagedImage, [0 255]);
    title([num2str(rate), '% Missing']);

    % Print the results.
    fprintf('\nMissing rate: %d%%\n', rate);
    fprintf('Missing pixels: %d\n', actualMissing);
    fprintf('Observed pixels: %d\n', actualObserved);
    fprintf('All checks passed.\n');
end