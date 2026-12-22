function test_fsdr_fast()
%TEST_FSDR_FAST Check graph reuse, whitening and calibration against direct fits.
saved = rng; recover = onCleanup(@()rng(saved)); %#ok<NASGU>
prior = path; restore = onCleanup(@()path(prior)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'func'));
rng(13,'twister');

% Duplicates outnumber the requested neighbors. Self may lose a tie when
% strictK is off. Compare the original row order to an exhaustive search.
P = repmat([eye(4);zeros(1,4);1 1 0 1],24,1);
P = P(randperm(size(P,1)),:);
for strict = [false true]
    for k = [3 26]
        for weight = {'Cosine','HeatKernel','Binary'}
            opt = struct('WeightMode',weight{1},'strictK',strict,'k',k,'t',2);
            ref = direct_graph(P,opt);
            assert(norm(fsdr_graph(P,opt)-ref,'fro')<1e-12);
            assert(norm(fsdr_graph(sparse(P),opt)-ref,'fro')<1e-12);
        end
    end
end

% In the short-design branch, whitening is applied directly to H'. Check
% the complete generalized eigenproblem instead of matching vector signs.
X = randn(62,43); Y = double(rand(8,62)>0.6);
H = bsxfun(@minus,X,mean(X,1));
o = struct('alg','lpp','optw',struct('k',6,'WeightMode','Binary'),'dim',5);
for a = {'lpp','hsl'}
    o.alg = a{1};
    if strcmp(o.alg,'lpp')
        W = fsdr_graph(X,o.optw);
        B = H'*diag(full(sum(W,2)))*H;
    else
        W = fsdr_graph(Y',o.optw);
        D = diag(sqrt(full(sum(W,2))));
        W = D*W*D;
        B = H'*H;
    end
    A = H'*W*H;
    [V,L] = eig((A+A')/2,(B+B')/2+eye(size(B)));
    [~,ix] = sort(abs(diag(L)),'descend');
    V = V(:,ix(1:o.dim));
    V = bsxfun(@rdivide,V,sqrt(sum(V.^2,1)));
    model = FSDR_fit(X,Y,o);
    assert(norm(V*V'-model.U*model.U','fro')<1e-7);
end

% One positive label in the entire training set. Some inner folds have no
% validation positives and others see constant labels only.
o = struct('alg','pca','threshold','cv','dim',3);
m = FSDR_fit(X,sparse(1,2,1,2,62),o);
assert(m.threshold==0.5);
m = FSDR_fit(X,ones(1,62),o);
assert(m.threshold==0.5);
fprintf('PASS repeated graph queries, short-design whitening and tied cutoffs.\n');
end

function W = direct_graph(P,opt)
n = size(P,1);
W = zeros(n);
for i=1:n
    d = sum(bsxfun(@minus,P,P(i,:)).^2,2);
    if opt.strictK, d(i) = Inf; end
    [~,ix] = sort(d);
    j = ix(1:opt.k+double(~opt.strictK));
    switch opt.WeightMode
        case 'Cosine'
            norms = sqrt(max(1e-14,sum(P(j,:).^2,2)));
            dot = P(j,:)*P(i,:)';
            W(i,j) = (dot./(max(1e-7,norm(P(i,:)))*norms))';
        case 'HeatKernel'
            W(i,j) = exp(-d(j)/(2*opt.t^2))';
        otherwise
            W(i,j) = 1;
    end
    W(i,i) = 0;
end
W = max(W,W');
end
