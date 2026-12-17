%% SVT_FACEOFF
% Evaluates facial recognition accuracy (Face-Off) on images degraded by 
% missing pixels and reconstructed via Singular Value Thresholding (SVT).

clear;
clc;
close all;

rng(42); % Fixed seed for reproducible pixel masks and test selections

%% 1. Auto-Locate Files & Build the Face Recognition Library
scriptDir = fileparts(mfilename('fullpath'));
if ~isempty(scriptDir)
    addpath(scriptDir);
    cd(scriptDir);
end

% Locate s1/1.pgm automatically if it sits inside a subfolder
if ~exist(fullfile('s1', '1.pgm'), 'file')
    found = dir(fullfile('**', 's1', '1.pgm'));
    if ~isempty(found)
        cd(fileparts(found(1).folder));
    else
        error('Cannot find s1/1.pgm. Set MATLAB Current Folder to the folder containing s1..s40.');
    end
end

% Detect all available subject folders
availSubjects = [];
for s = 1:40
    if exist(fullfile(sprintf('s%d', s), '1.pgm'), 'file')
        availSubjects(end+1) = s; %#ok<AGROW>
    end
end

numSubjects = length(availSubjects);
trainPoses  = 1:9;
testPose    = 10;

imgRows   = 112;
imgCols   = 92;
numPixels = imgRows * imgCols;

numTrainCols = numSubjects * length(trainPoses);
library      = zeros(numPixels, numTrainCols);
subjLabels   = zeros(numTrainCols, 1);

colIdx = 1;
for sIdx = 1:numSubjects
    s = availSubjects(sIdx);
    for p = trainPoses
        library(:, colIdx) = loadface(s, p);
        subjLabels(colIdx) = s;
        colIdx = colIdx + 1;
    end
end

% Compute reduced QR factorization once for fast least-squares identification
[Q, R] = qr(library, 0);

%% 2. Configure SVT & Experiment Parameters
missingRates = [10, 30, 50]; % Percentages of missing pixels to test
testSubjects = availSubjects;    % Test across all detected subjects

maxIter = 1000;                  % Maximum SVT iterations
tol     = 1e-4;                  % Stopping tolerance


%% 3. Run the Face-Off Benchmark
numRates = length(missingRates);
numTests = length(testSubjects);

accOriginal = zeros(numRates, 1);
accDamaged  = zeros(numRates, 1);
accSVT      = zeros(numRates, 1);
meanPSNR    = zeros(numRates, 1);
meanConfSVT = zeros(numRates, 1);

sampleViz = cell(numRates, 3);

fprintf('Running SVT Face-Off across %d subjects and %d missing rates...\n\n', ...
    numTests, numRates);

for rIdx = 1:numRates
    rate = missingRates(rIdx);
    tau  = (12 + 0.45 * rate) * sqrt(numPixels); % Rate-adaptive threshold
    
    correctOrig = 0;
    correctDmg  = 0;
    correctSVT  = 0;
    psnrList    = zeros(numTests, 1);
    confList    = zeros(numTests, 1);
    
    for tIdx = 1:numTests
        trueSubj = testSubjects(tIdx);
        
        xOrig = loadface(trueSubj, testPose);
        imgOrig = reshape(xOrig, [imgRows, imgCols]);
        
        [imgDmg, mask] = missingpixels(imgOrig, rate);
        
        actualObserved = sum(mask(:));
        delta = min((numPixels / actualObserved) * 0.85, 1.95);
        
        [imgSVT, ~] = svt_inpaint(imgDmg, mask, tau, delta, maxIter, tol);
        imgSVT = min(max(imgSVT, 0), 255);
        
        missingMask = ~mask;
        mse = mean((imgOrig(missingMask) - imgSVT(missingMask)).^2);
        psnrList(tIdx) = 20 * log10(255 / max(sqrt(mse), eps));
        
        [predOrig, ~]       = identiface(Q, R, subjLabels, imgOrig(:));
        [predDmg,  ~]       = identiface(Q, R, subjLabels, imgDmg(:));
        [predSVT,  confSVT] = identiface(Q, R, subjLabels, imgSVT(:));
        
        correctOrig = correctOrig + (predOrig == trueSubj);
        correctDmg  = correctDmg  + (predDmg  == trueSubj);
        correctSVT  = correctSVT  + (predSVT  == trueSubj);
        confList(tIdx) = confSVT;
        
        if tIdx == 1
            sampleViz{rIdx, 1} = imgOrig;
            sampleViz{rIdx, 2} = imgDmg;
            sampleViz{rIdx, 3} = imgSVT;
        end
    end
    
    accOriginal(rIdx) = (correctOrig / numTests) * 100;
    accDamaged(rIdx)  = (correctDmg  / numTests) * 100;
    accSVT(rIdx)      = (correctSVT  / numTests) * 100;
    meanPSNR(rIdx)    = mean(psnrList);
    meanConfSVT(rIdx) = mean(confList);
end

%% 4. Display Summary Table
resultsTable = table(missingRates', accOriginal, accDamaged, accSVT, meanPSNR, meanConfSVT, ...
    'VariableNames', {'MissingPct', 'OrigAccPct', 'DamagedAccPct', 'SVTAccPct', 'MeanPSNR_dB', 'MeanSVTConf'});
disp(resultsTable);

%% 5. Visual Comparison (First Subject across Missing Rates)
figure('Name', 'SVT Face-Off Visual Comparison', 'Position', [100, 100, 800, 900]);
for rIdx = 1:numRates
    rate = missingRates(rIdx);
    
    subplot(numRates, 3, (rIdx-1)*3 + 1);
    imshow(sampleViz{rIdx, 1}, [0 255]);
    if rIdx == 1, title('Original (Pose 10)'); end
    ylabel([num2str(rate), '% Missing'], 'FontWeight', 'bold');
    
    subplot(numRates, 3, (rIdx-1)*3 + 2);
    imshow(sampleViz{rIdx, 2}, [0 255]);
    if rIdx == 1, title('Damaged Input'); end
    
    subplot(numRates, 3, (rIdx-1)*3 + 3);
    imshow(sampleViz{rIdx, 3}, [0 255]);
    if rIdx == 1, title('SVT Reconstructed'); end
end