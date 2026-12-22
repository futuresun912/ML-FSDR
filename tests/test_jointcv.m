function test_jointcv()
%TEST_JOINTCV Compare with independent exhaustive ridge fits and Evaluation.
root = fileparts(fileparts(mfilename('fullpath')));
saved = path; state = rng;
restorePath = onCleanup(@()path(saved)); %#ok<NASGU>
restoreRNG = onCleanup(@()rng(state)); %#ok<NASGU>
addpath(root,fullfile(root,'func'),fullfile(root,'eval'));
opts = struct('dim',0,'threshold','jointcv','lambda',.31);
% Arrange identical validation sets across MATLAB and Octave RNGs.
n = 22; z = (1:n)';
X = [cos(.31*z) sin(.11*z) cos(.81*z) sin(.75*z)];
Y = [X(:,1)+.15*cos(z)>.1, X(:,2)+.15*sin(2*z)>.35, ...
    X(:,3)+X(:,4)+.15*cos(3*z)>.1]';
rng(17,'twister'); order = randperm(n);
D = [ones(n,1) X];
grid = .5:-.025:.05;
penalties = zeros(3,5); utility = zeros(numel(grid),5,3);
for f=1:3
    te = mod(z-1,3)==f-1;
    A = D(~te,:); B = double(Y(:,~te))';
    assert(all(any(B,1) & ~all(B,1)));
    scale = norm(X(~te,:),'fro')^2/size(X,2);
    penalties(f,:) = [opts.lambda scale*[.01 .1 1 10]];
    for j=1:5
        W = (A'*A + penalties(f,j)*eye(size(A,2))) \ (A'*B);
        scores = (D(te,:)*W)';
        for k=1:numel(grid)
            [e,h,a,u] = Evaluation(scores>=grid(k),Y(:,te));
            utility(k,j,f) = e+h+a+u;
        end
    end
end
% The 8/7/7 split distinguishes equal fold weights from pooled scores.
q = sum(utility,3);
[~,idx] = max(q(:));
[k,j] = ind2sub(size(q),idx);
assert(j==3 && k==2);
X(order,:) = X; Y(:,order) = Y;
before = rng;
m = FSDR_fit(X,Y,opts);
assert(isequal(before,rng) && m.threshold==grid(k));
assert(abs(m.lambda-mean(penalties(:,j)))<1e-12);
% Equal decisions select the original penalty and largest cutoff. With
% zero features the four energy-scaled penalties are all ineligible.
Y = [ones(1,6) zeros(1,3)];
rng(17,'twister'); order = randperm(9);
Y(:,order) = Y;
for value=[0 .001]
    m = FSDR_fit(value*ones(9,2),Y,opts);
    assert(m.lambda==opts.lambda && m.threshold==.5);
end
% A single zero-energy training fold rules out a scale even when its
% two valid folds alone would outscore the supplied, large penalty.
X = zeros(9,2); X(order(1:3:end),:) = .001;
opts.lambda = 1000;
m = FSDR_fit(X,Y,opts);
assert(m.lambda==opts.lambda && m.threshold==.5);
fprintf('PASS joint ridge and cutoff selection against exhaustive fits.\n');
end
