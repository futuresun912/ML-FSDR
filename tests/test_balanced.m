function test_balanced()
%TEST_BALANCED Check held-out coordinate scores by changing one label directly.
root = fileparts(fileparts(mfilename('fullpath')));
saved = path; state = rng;
cleanup = onCleanup(@()restore(saved,state)); %#ok<NASGU>
addpath(root,fullfile(root,'func'),fullfile(root,'eval'));
rng(17,'twister');
n = 96;
idx = randperm(n); v = false(1,n); v(idx(1:3:end)) = true;
% Fix the actual split contents across MATLAB and Octave random streams.
z = (1:n)';
features = [cos(z*.3),sin(z*.7),cos(z*.2),sin(z*.13)];
truth = [features(:,1)>.2, features(:,2)>.75, ...
    features(:,3)+features(:,4)>.1, false(n,1)]';
X = zeros(size(features)); Y = zeros(size(truth));
order = [find(~v) find(v)];
X(order,:) = features; Y(:,order) = truth;
before = rng;
m = FSDR_fit(X,Y,struct('dim',0,'threshold','balanced'));
assert(isequal(before,rng));
A = X(~v,:); B = X(v,:); V = Y(:,v);
grid = .5:-.025:.05;
support = min(sum(V,2),sum(~V,2));
best = -1;
for penalty=[.1 sum(A(:).^2)/size(A,2)*[.01 .1 1 10]]
    [~,s] = BR(A,Y(:,~v),B,penalty);
    [~,i] = max(arrayfun(@(t)utility(s>=t,V),grid));
    base = grid(i);
    change = zeros(size(support));
    for j=1:size(Y,1)
        P = s>=base;
        for k=1:numel(grid)
            P(j,:) = s(j,:)>=grid(k);
            values(k) = utility(P,V); %#ok<AGROW>
        end
        [~,i] = max(values);
        change(j) = (grid(i)-base)*support(j)/(support(j)+5);
    end
    for w=[0 .5 1]
        cut = base + w*change;
        score = utility(bsxfun(@ge,s,cut),V);
        if score>best
            best = score; lambda = penalty; target = cut;
        end
    end
end
assert(abs(m.lambda-lambda)<1e-10 && norm(m.threshold-target)<1e-10);
assert(numel(unique(m.threshold))>1);
[H,~,Z] = FSDR_predict(m,B);
assert(isequal(B,Z) && ~any(H(end,:)));
% Projection, column selection, and previously unseen test batches.
for name={'opls','reader'}
    opts = struct('alg',name{1},'dim',2,'threshold','balanced');
    m = FSDR_fit(sparse(X),sparse(Y),opts);
    [H,S,Z] = FSDR_predict(m,sparse(B));
    expected = bsxfun(@minus,B,full(m.center))*m.U;
    assert(norm(Z-expected,'fro')<1e-10);
    assert(norm(S-m.W*[ones(size(Z,1),1) Z]','fro')<1e-10);
    assert(isequal(H,FSDR_predict(m,B)));
    [~,~,Z] = FSDR_predict(m,B([],:));
    assert(isequal(size(Z),[0 m.dimension]));
end
% Singleton validation and degenerate features need no adaptive cutoff.
m = FSDR_fit(ones(3,4),[1 1 1;0 0 0],struct('dim',2,'threshold','balanced'));
assert(isequal(m.threshold,[.5;.5]) && m.lambda==.1);
fprintf('PASS label-wise calibration against direct changes and design reuse.\n');
end

function s = utility(P,Y)
[e,h,a,b] = Evaluation(P,Y);
s = e+h+a+b;
end

function restore(saved,state)
path(saved); rng(state);
end
