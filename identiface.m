function [s, conf] = identiface(Q, R, subj, z)
% IDENTIFACE Identify the subject in image z using the library's QR factors.
%   Q, R : reduced QR factors of the library matrix (library = Q*R)
%   subj : n-vector of subject numbers, one per library column
%   z    : image in column form
%   s    : subject number judged the best match
%   conf : confidence in [0,1]

z = double(z(:));
nz = norm(z);
if nz == 0
    s = subj(1); conf = 0; return
end

% Least squares solution of min ||z - A*x||_2 using the reduced QR
c = Q' * z;
x = R \ c;

% Relative residual where how well the library explains z (0 = perfectly)
rho = norm(z - Q*c) / nz;

% Score each subject by the sum of their coefficients (equation (1))
subjects = unique(subj);
score = zeros(numel(subjects), 1);
for k = 1:numel(subjects)
    score(k) = sum((x(subj == subjects(k))));
end
p = score / sum(score);   % normalize so scores sum to 1

% Best match and runner-up
[psorted, idx] = sort(p, 'descend');
s = subjects(idx(1));
if numel(psorted) > 1
    margin = psorted(1) - psorted(2);
else
    margin = psorted(1);
end

% Confidence: large margin AND small residual
conf = margin * (1 - rho);
conf = min(max(conf, 0), 1);
end
