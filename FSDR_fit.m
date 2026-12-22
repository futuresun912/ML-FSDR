function model = FSDR_fit(X,Y,opts)
%FSDR_FIT Train a reusable low-dimensional projection and ridge classifier.
%   model = FSDR_fit(X,Y,opts) expects N-by-D features and L-by-N labels.
%   Options include alg, dim, gamma, beta, optw, lambda and threshold. A numeric
%   threshold may be scalar or one per label. 'cv' runs inner cross-validation.
%   'holdout' tunes ridge and cutoff on one training split. 'balanced'
%   also considers shrunk, label-specific cutoffs on that same split.
%   'jointcv' chooses a shared cutoff and penalty scale using three folds.
%   For READER, opts.unlabeled can provide extra training rows without labels.
if nargin < 3, opts = struct(); end
validateattributes(X,{'numeric','logical'},{'2d','nonempty','finite','real'});
validateattributes(Y,{'numeric','logical'},{'2d','nonempty','binary','real'});
if size(Y,2) ~= size(X,1)
    error('FSDR:Size','Expected one column of Y per row of X.');
end
o = parse_options(opts,size(Y,1));
if ~isempty(o.unlabeled)
    if ~any(strcmp(o.alg,{'reader','reader_stable'}))
        error('FSDR:Unlabeled','Only READER accepts extra unlabeled training rows.');
    end
    validateattributes(o.unlabeled,{'numeric','logical'},{'2d','real','finite','ncols',size(X,2)});
end
% Make the bundled helpers available even if only the root is on the path.
folder = fullfile(fileparts(mfilename('fullpath')),'func');
if ~strcmp(which('BR'),fullfile(folder,'BR.m')) || ...
        ~strcmp(which('fsdr_graph'),fullfile(folder,'fsdr_graph.m'))
    original = path;
    cleanup = onCleanup(@()path(original)); %#ok<NASGU>
    addpath(folder);
    if ~strcmp(which('BR'),fullfile(folder,'BR.m'))
        error('FSDR:Path','Another BR.m takes precedence. Run from the ML-FSDR root.');
    end
end
X = double(X); Y = double(Y);
% A sparse product of two moderately populated factors may be much
% slower than a dense Gram product. Bound conversion to 32 MiB and skip
% objectives that do not need a sample or feature Gram matrix.
if issparse(X) && numel(X)<=2^22 && nnz(X)>=numel(X)/20 && ...
        o.dim>0 && o.dim<size(X,2) && ~any(strcmp(o.alg,{'mddm','reader','reader_stable','mlsf'}))
    X = full(X);
end
if ischar(o.threshold)
    [o.threshold,o.lambda] = calibrate(X,Y,o);
end
model = fit_one(X,Y,o);
end

function [model,Z] = fit_one(X,Y,o)
[n,d] = size(X);
reduce = o.dim > 0 && o.dim < d;
columns = [];
if ~reduce
    U = []; center = []; Z = X;
elseif any(strcmp(o.alg,{'reader','reader_stable','mlsf'}))
    order = FSDR_select(X,Y,o.alg,o.unlabeled);
    columns = order(1:o.dim);
    U = sparse(columns,1:o.dim,1,d,o.dim);
    center = sparse(1,d);
    Z = X(:,columns);
else
    [center,U] = project(X,Y,o);
    Z = bsxfun(@minus,X*U,center*U);
end
[~,~,W] = BR(Z,Y,zeros(0,size(Z,2)),o.lambda);
count = full(sum(Y,2));
model = struct('alg',o.alg,'numFeatures',d,'reduced',reduce,'center',center,...
    'U',U,'W',W,'columns',columns,'lambda',o.lambda,'threshold',o.threshold,'fixed',count==0 | count==n,...
    'value',double(count==n),'dimension',size(Z,2));
end

function o = parse_options(opts,L)
if ~isstruct(opts) || ~isscalar(opts)
    error('FSDR:Options','opts must be a scalar struct.');
end
o = struct('alg','pca','dim',50,'gamma',1,'beta',0.5,...
    'optw',struct('k',10,'WeightMode','Cosine'),'lambda',0.1,'threshold',0.5,'unlabeled',[]);
names = fieldnames(opts);
for i=1:numel(names)
    key = names{i};
    if ~isfield(o,key), error('FSDR:Options','Unknown option %s.',key); end
    o.(key) = opts.(key);
end
o.alg = validatestring(o.alg,{'pca','mddm','mlsi','cca','mlda','opls','hsl','lpp',...
    'reader','reader_stable','mlsf'});
validateattributes(o.dim,{'numeric'},{'scalar','integer','finite','real'});
validateattributes(o.gamma,{'numeric'},{'scalar','nonnegative','real','finite'});
validateattributes(o.beta,{'numeric'},{'scalar','>=',0,'<=',1,'real','finite'});
validateattributes(o.lambda,{'numeric'},{'scalar','positive','real','finite'});
o.dim = double(o.dim); o.gamma = double(o.gamma);
o.lambda = double(o.lambda); o.beta = double(o.beta);
if isempty(o.optw), o.optw = struct(); end
if ~isstruct(o.optw) || ~isscalar(o.optw)
    error('FSDR:Options','optw must be a scalar struct.');
end
if ischar(o.threshold) || isstring(o.threshold)
    o.threshold = validatestring(o.threshold,{'cv','holdout','balanced','jointcv'});
else
    validateattributes(o.threshold,{'numeric'},{'vector','finite','real','nonempty'});
    if ~isscalar(o.threshold) && numel(o.threshold)~=L
        error('FSDR:Threshold','Use one threshold or one per label.');
    end
    o.threshold = double(o.threshold(:));
end
end

function [threshold,lambda] = calibrate(X,Y,o)
% Refit the projection and classifier, including feature selection, on
% every inner training partition, including for supervised projections.
n = size(X,1);
if n < 3, error('FSDR:Calibration','Need at least three training rows.'); end
saved = rng; cleanup = onCleanup(@()rng(saved)); %#ok<NASGU>
rng(17,'twister');
id = zeros(1,n); id(randperm(n)) = mod(0:n-1,3)+1;
grid = 0.5:-0.025:0.05;
balanced = strcmp(o.threshold,'balanced');
joint = strcmp(o.threshold,'jointcv');
tune = joint || balanced || strcmp(o.threshold,'holdout');
if joint
    utility = zeros(numel(grid),5);
    penalties = zeros(3,5);
end
lambda = o.lambda;
stats = zeros(2,numel(grid)); o.threshold = 0.5;
for j=1:3
    te = id==j; tr = ~te;
    inner = o;
    if isfield(o.optw,'gnd'), inner.optw.gnd = o.optw.gnd(tr); end
    if isfield(o.optw,'semiSplit')
        if ~islogical(o.optw.semiSplit) || numel(o.optw.semiSplit)~=n
            error('FSDR:Calibration','Use a logical semiSplit mask for calibration.');
        end
        inner.optw.semiSplit = o.optw.semiSplit(tr);
    end
    [m,Z] = fit_one(X(tr,:),Y(:,tr),inner);
    if tune
        % Reuse one honest inner projection for every ridge candidate.
        % Neither the ranking nor the scale uses validation rows.
        energy = full(sum(Z(:).^2))/max(1,size(Z,2));
        candidates = [o.lambda energy*[.01 .1 1 10]];
        best = -1;
        labels = logical(full(Y(:,te)));
        target = sum(labels,2);
        [h,s,T] = FSDR_predict(m,X(te,:));
        if joint, penalties(j,:) = candidates; end
        for c=1:numel(candidates)
            penalty = candidates(c);
            if penalty<=0 || ~isfinite(penalty), continue; end
            if c>1
                % Validation features are unchanged when only ridge varies.
                [~,s] = BR(Z,Y(:,tr),T,penalty);
            end
            s(m.fixed,:) = h(m.fixed,:);
            top = -1;
            for i=1:numel(grid)
                cut = grid(i);
                score = quality(s>=cut,labels,target);
                if joint
                    utility(i,c) = utility(i,c)+score;
                    continue
                end
                if score>top
                    top = score; base = cut;
                end
            end
            if joint, continue; end
            if balanced
                [base,top] = label_cutoffs(s,labels,target,grid,base,top,m.fixed);
            end
            if top>best
                best = top; threshold = base; lambda = penalty;
            end
        end
        if joint, continue; end
        return
    end
    stats = stats+bins(m,X(te,:),Y(:,te),grid);
end
if joint
    % Aggregate by relative scale across independently fitted projections.
    % Each validation fold contributes once. Grid order breaks ties.
    utility(:,any(~isfinite(penalties) | penalties<=0,1)) = -Inf;
    [~,idx] = max(utility(:));
    [row,c] = ind2sub(size(utility),idx);
    threshold = grid(row);
    if c>1, lambda = mean(penalties(:,c)); end
    return
end
stats = cumsum(stats,2);
[~,i] = max(2*stats(1,:)./max(1,stats(2,:)+nnz(Y)));
threshold = grid(i);
end

function score = quality(p,labels,target)
% Sum of the four validation metrics. Strict comparisons preserve ties.
tp = sum(p & labels,2);
total = target+sum(p,2);
wrong = p~=labels;
score = mean(~any(wrong,1)) + 1 - nnz(wrong)/numel(labels) + ...
    mean(2*tp./max(1,total)) + 2*sum(tp)/max(1,sum(total));
end

function [cuts,best] = label_cutoffs(s,labels,target,grid,base,best,fixed)
% Score changing one label at a time, holding all others at the common
% cutoff. An example can match exactly only if all other labels match.
[L,n] = size(labels);
p = s>=base;
wrong = p~=labels;
eligible = bsxfun(@eq,sum(wrong,1),wrong);
tp = sum(p & labels,2);
total = target+sum(p,2);
otherTP = sum(tp)-tp;
otherTotal = sum(total)-total;
peak = -inf(L,1);
proposal = zeros(L,1);
for cut=grid
    p = s>=cut;
    tp = sum(p & labels,2);
    total = target+sum(p,2);
    correct = p==labels;
    % Multiply by L and omit terms independent of this label's cutoff.
    local = 2*tp./max(1,total) + mean(correct,2) + ...
        L*(mean(correct & eligible,2)+2*(otherTP+tp)./max(1,otherTotal+total));
    update = local>peak;
    proposal(update) = cut;
    peak(update) = local(update);
end
% Shrink by minority support with five pseudo-observations at the global
% cutoff. Recheck the full set of simultaneous changes against the baseline.
support = min(target,n-target);
shift = (support./(support+5)).*(proposal-base);
shift(fixed) = 0;
cuts = repmat(base,L,1);
for step=[0.5 1]
    trial = base + step*shift;
    value = quality(bsxfun(@ge,s,trial),labels,target);
    if value>best
        best = value; cuts = trial;
    end
end
end

function counts = bins(m,T,Y,grid)
[h,s] = FSDR_predict(m,T);
% One histogram per class avoids materializing a logical matrix
% for every cutoff. histc includes equality in the higher bin.
s(m.fixed,:) = h(m.fixed,:);
positive = logical(full(Y));
edges = [fliplr(grid) Inf];
totals = histc(s(:),edges); %#ok<HISTC>
hits = zeros(size(edges));
if any(positive(:))
    hits = histc(s(positive),edges); %#ok<HISTC>
end
counts = [reshape(hits(end-1:-1:1),1,[]); ...
    reshape(totals(end-1:-1:1),1,[])];
end

function [center,U] = project(X,Y,o)
[n,d] = size(X); k = o.dim;
center = full(mean(X,1));
% Resolve constant inputs before centering. For repeated decimals, floating
% point mean subtraction can otherwise create a false nonzero direction.
if n==1 || all(max(X,[],1)==min(X,[],1))
    U = zeros(d,0);
    return
end
if strcmp(o.alg,'mlda')
    % Label affinity is cosine similarity. Empty label sets carry no mass.
    J = Y(any(Y,2),:);
    if isempty(J), U = zeros(d,0); return; end
    normJ = sqrt(full(sum(J.^2,2)));
    C = full(J*J')./(normJ*normJ');
    Yc = J'*C;
    Z = bsxfun(@rdivide,Yc,max(1,full(sum(J,1))'));
    center = (sum(Yc,2)'*X)/sum(Yc(:));
end
if any(strcmp(o.alg,{'hsl','lpp'}))
    if strcmp(o.alg,'hsl'), W = fsdr_graph(Y',o.optw);
    else, W = fsdr_graph(X,o.optw);
    end
    deg = full(sum(W,1))';
end
% For wide inputs, all nonzero eigenvectors lie in the centered row
% span. Map only the selected directions back to the original features.
% MDDM can use the cross-covariance factor directly at any aspect ratio.
wide = d > 1.5*n && ~strcmp(o.alg,'mddm');
T = [];
if wide
    if issparse(X)
        K = full(X*X'); a = X*center';
        K = bsxfun(@minus,bsxfun(@minus,K,a),a')+center*center';
    else
        H = bsxfun(@minus,X,center);
        K = H*H';
    end
    if strcmp(o.alg,'pca')
        P = leading(K,k);
        U = cross_matrix(X,center,P);
        U = normalize_basis(U);
        return
    end
    [P,s] = positive_eig(K);
    if isempty(s), U = zeros(d,0); return; end
    H = bsxfun(@times,P,sqrt(s)');
    T = bsxfun(@rdivide,P,sqrt(s)');
    mu = [];
elseif issparse(X)
    % Center sparse designs algebraically. The centered N-by-D matrix
    % would otherwise be dense even when the input contains few nonzeros.
    H = X; mu = center;
else
    H = bsxfun(@minus,X,center);
    mu = [];
end
r = size(H,2);
if nnz(H)==0, U = zeros(d,0); return; end
if any(strcmp(o.alg,{'pca','mlsi','hsl','cca','opls'}))
    if wide, G = diag(s); else, G = scatter_matrix(H,mu,[]); end
end
if any(strcmp(o.alg,{'mddm','mlsi','opls','cca'}))
    J = full(Y(any(Y,2),:)');
    J = bsxfun(@minus,J,mean(J,1));
    if strcmp(o.alg,'cca')
        % The orthonormal column space implements a pseudoinverse on the
        % label covariance, even with repeated or linearly dependent labels.
        J = thin(J,size(J,2));
    end
    F = cross_matrix(H,mu,J);
end
% Generalized objectives A u = lambda B u use a symmetric whitening.
% If A = F F', a thin SVD on the whitened factor replaces the D-by-D A.
switch o.alg
    case 'pca'
        V = leading(G,k);
    case 'mddm'
        V = thin(F,k);
    case {'opls','cca'}
        V = solve_factor(G,F,k,o.gamma);
    case 'mlda'
        G = scatter_matrix(H,mu,sum(Z,2));
        F = bsxfun(@rdivide,cross_matrix(H,mu,Z),sqrt(sum(Z,1)));
        V = solve_factor(G,F,k,o.gamma);
    case 'mlsi'
        if o.beta==1
            V = solve_factor(G,F,k,o.gamma);
        else
            [L,Tw] = whiten(G,o.gamma);
            M = [sqrt(1-o.beta)*G sqrt(o.beta)*F];
            if isempty(L)
                R = Tw'*M;
                V = Tw*leading(R*R',k);
            else
                R = L\M;
                V = L'\leading(R*R',k);
            end
        end
    case {'hsl','lpp'}
        if strcmp(o.alg,'hsl')
            E = spdiags(sqrt(deg),0,n,n);
            W = E*W*E;
        else
            G = scatter_matrix(H,mu,deg);
        end
        [L,Tw] = whiten(G,o.gamma);
        if ~isempty(L) && isempty(mu) && n<=2*r
            % For a short dense design, whiten H' once instead of
            % solving against both sides of the r-by-r scatter matrix.
            Q = L\H';
            V = L'\leading((Q*W)*Q',k);
        else
            A = scatter_matrix(H,mu,W);
            if isempty(L)
                V = Tw*leading(Tw'*A*Tw,k);
            else
                V = L'\leading(L\(L\A)',k);
            end
        end
end
if wide
    V = cross_matrix(X,center,T*V);
end
U = normalize_basis(V);
if size(U,1)~=d || size(U,2)>min(k,r) || any(~isfinite(U(:)))
    error('FSDR:Projection','Invalid projection. Check input scaling and gamma.');
end
end

function U = normalize_basis(V)
lengths = sqrt(sum(V.^2,1));
if any(~isfinite(lengths))
    error('FSDR:Scaling','Nonfinite projection norm. Check feature scaling.');
end
keep = lengths>0;
U = bsxfun(@rdivide,V(:,keep),lengths(keep));
end

function F = cross_matrix(X,mu,Z)
F = X'*Z;
if ~isempty(mu), F = F-mu'*sum(Z,1); end
end

function G = scatter_matrix(X,mu,W)
n = size(X,1);
if isempty(W)
    WX = X; mass = n;
elseif isvector(W) && isempty(mu)
    % X is centered already. Symmetric scaling gives a single Gram
    % product and avoids a sparse diagonal multiply on dense designs.
    Q = bsxfun(@times,X,sqrt(W));
    G = Q'*Q;
    return
elseif isempty(mu)
    % Sparse W stores columns contiguously. Accumulate each output
    % column from the corresponding neighbors before multiplying by X.
    G = (X'*W)*X;
    return
elseif isvector(W)
    WX = spdiags(W,0,n,n)*X; mass = sum(W);
else
    WX = W*X; mass = full(sum(W(:)));
end
G = full(X'*WX);
if ~isempty(mu)
    z = mu'*full(sum(WX,1));
    G = (G-z)-z'+mass*(mu'*mu);
end
end

function V = thin(F,k)
if isempty(F) || nnz(F)==0, V = zeros(size(F,1),0); return; end
[V,S,~] = svd(full(F),'econ');
s = diag(S);
r = min(k,sum(s > max(size(F))*eps(max(s))));
V = V(:,1:r);
end

function [P,s] = positive_eig(B)
[P,D] = eig((B+B')/2);
s = diag(D);
tol = max(size(B))*eps(max(abs(s)));
if any(s < -10*tol)
    error('FSDR:Indefinite','Metric matrix must be positive semidefinite.');
end
keep = s>tol;
P = P(:,keep); s = s(keep);
end

function [L,T] = whiten(G,gamma)
r = size(G,1); G = (G+G')/2;
G(1:r+1:end) = G(1:r+1:end)+gamma;
if gamma>0
    [L,flag] = chol(G,'lower');
    if ~flag, T = []; return; end
end
[P,s] = positive_eig(G);
L = []; T = bsxfun(@rdivide,P,sqrt(s)');
end

function V = solve_factor(G,F,k,gamma)
[L,T] = whiten(G,gamma);
if isempty(L)
    V = T*thin(T'*F,k);
else
    V = L'\thin(L\F,k);
end
end

function V = leading(A,k)
% Match eigs' original largest-magnitude convention, including on graphs.
n = size(A,1);
if n==0 || nnz(A)==0, V = zeros(n,0); return; end
A = (A+A')/2;
direct = n<=96 || k>=n/3;
if ~direct
    initial = sin((1:n)'*sqrt(2))+cos((1:n)'*sqrt(3));
    opts = struct('v0',initial/norm(initial),'tol',1e-10,'maxit',500);
    [V,D,flag] = eigs(A,k,'lm',opts);
    direct = flag~=0 || any(~isfinite(diag(D)));
end
if direct
    [V,D] = eig(A);
end
[s,i] = sort(abs(diag(D)),'descend');
count = min(k,sum(s>n*eps(max(s))));
V = V(:,i(1:count));
end
