% test inpainting using svt [GI CHANGE NAKO NI TRY]
% Tests missing-pixel removal at 10%, 30%, and 50%.

clear;
clc;
close all;

rng(1); % Makes the random selections reproducible.

% Load and reshape the original face.
x = loadface(4,3);
originalImage = reshape(x, [112,92]);

% Convert image to double precision 
originalImage = double(originalImage);

% Check pixels
fprintf('Minimum pixel value: %.2f\n', min(originalImage(:)));
fprintf('Maximum pixel value: %.2f\n', max(originalImage(:)));

% Experimental Parameters!

missingRates = [10, 30, 50];    % missing pixels
tau = 100 * sqrt(112 * 92);      % tau for svt
maxIter = 1000;                 % iterations for svt
tol = 1e-5;                     % tolerance for svt

figure;
results = zeros(length(missingRates), 5);

% Perform missing pixels !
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

    % Print the results.
    fprintf('\nMissing rate: %d%%\n', rate);
    fprintf('Missing pixels: %d\n', actualMissing);
    fprintf('Observed pixels: %d\n', actualObserved);
    fprintf('All checks passed.\n');

    % Determine step size
    delta = min(((112*92)/actualObserved), 1.99);

    % Reconstruct image using SVT
    [reconstructedImage, info] = svt_inpaint( ...
        damagedImage, mask, tau, delta, maxIter, tol);

    % Evaluate reconstruction

    Missing = ~mask;

    mse = mean((originalImage(Missing) - ...
        reconstructedImage(Missing)).^2);

    rmse = sqrt(mse);

    peakValue = 255;
    psnrValue = 20 * log10(peakValue / rmse);

    % Display original image
    subplot(length(missingRates), 3, (k-1)*3 + 1);
    imshow(originalImage, [0 255]);
    title('Original');

    % Display damaged image
    subplot(length(missingRates), 3, (k-1)*3 + 2);
    imshow(damagedImage, [0 255]);
    title([num2str(rate), '% Missing']);

    % Display reconstructed image (inpainted)
    subplot(length(missingRates), 3, (k-1)*3 + 3);
    imshow(reconstructedImage, [0 255]);
    title('SVT Reconstructed');

    % Store results

    results(k,:) = [rate, rmse, psnrValue, info.iterations, info.converged];

    % Print results

    fprintf('\nMissing Rate: %d%%\n', rate);
    fprintf('RMSE: %.6f\n', rmse);
    fprintf('PSNR: %.4f dB\n', psnrValue);
    fprintf('Iterations: %d\n', info.iterations);
    fprintf('Converged: %d\n', info.converged);
   
end

% Display results table

resultsTable = array2table(results, ...
    'VariableNames', {'MissingRate', 'RMSE', ...
    'PSNR', 'Iterations', 'Converged'});

disp(resultsTable);