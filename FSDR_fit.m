function model = FSDR_fit(X,Y,opts)
%FSDR_FIT Train a reusable low-dimensional projection and ridge classifier.
%   model = FSDR_fit(X,Y,opts) expects N-by-D features and L-by-N labels.
%   Options: alg, dim, gamma, beta, optw, lambda and threshold. A numeric
%   threshold may be scalar or one per label. 'cv' runs inner cross-validation.
if nargin < 3, opts = struct(); end
validateattributes(X,{'numeric','logical'},{'2d','nonempty','finite','real'});
validateattributes(Y,{'numeric','logical'},{'2d','nonempty','binary','real'});
if size(Y,2) ~= size(X,1)
    error('FSDR:Size','Expected one column of Y per row of X.');
end
o = parse_options(opts,size(Y,1));
% Make the bundled helpers available even if only the root is on the path.
folder = fullfile(fileparts(mfilename('fullpath')),'func');
if ~strcmp(which('BR'),fullfile(folder,'BR.m')) || ...
        ~strcmp(which('fsdr_graph'),fullfile(folder,'fsdr_graph.m'))
    original = path;
    cleanup = onCleanup(@()path(original)); %#ok<NASGU>
    addpath(folder);
end
X = double(X); Y = double(Y);
if ischar(o.threshold)
    o.threshold = calibrate(X,Y,o);
end
model = fit_one(X,Y,o);
end

function model = fit_one(X,Y,o)
[n,d] = size(X);
reduce = o.dim > 0 && o.dim < d;
if ~reduce
    U = []; center = []; Z = X;
else
    [center,U] = project(X,Y,o);
    Z = bsxfun(@minus,X*U,center*U);
end
[~,~,W] = BR(Z,Y,zeros(0,size(Z,2)),o.lambda);
count = full(sum(Y,2));
model = struct('alg',o.alg,'numFeatures',d,'reduced',reduce,'center',center,...
    'U',U,'W',W,'threshold',o.threshold,'fixed',count==0 | count==n,...
    'value',double(count==n),'dimension',size(Z,2));
end

function o = parse_options(opts,L)
if ~isstruct(opts) || ~isscalar(opts)
    error('FSDR:Options','opts must be a scalar struct.');
end
o = struct('alg','pca','dim',50,'gamma',1,'beta',0.5,...
    'optw',struct('k',10,'WeightMode','Cosine'),'lambda',0.1,'threshold',0.5);
names = fieldnames(opts);
for i=1:numel(names)
    key = names{i};
    if ~isfield(o,key), error('FSDR:Options','Unknown option %s.',key); end
    o.(key) = opts.(key);
end
o.alg = validatestring(o.alg,{'pca','mddm','mlsi','cca','mlda','opls','hsl','lpp'});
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
    o.threshold = validatestring(o.threshold,{'cv'});
else
    validateattributes(o.threshold,{'numeric'},{'vector','finite','real','nonempty'});
    if ~isscalar(o.threshold) && numel(o.threshold)~=L
        error('FSDR:Threshold','Use one threshold or one per label.');
    end
    o.threshold = double(o.threshold(:));
end
end

function threshold = calibrate(X,Y,o)
% One global micro-F1 threshold. Refit the projection as well as BR on
% every inner training partition, including for supervised projections.
n = size(X,1);
if n < 3, error('FSDR:Calibration','Need at least three training rows.'); end
saved = rng; cleanup = onCleanup(@()rng(saved)); %#ok<NASGU>
rng(17,'twister');
id = zeros(1,n); id(randperm(n)) = mod(0:n-1,3)+1;
grid = 0.5:-0.025:0.05;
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
    m = fit_one(X(tr,:),Y(:,tr),inner);
    [h,s] = FSDR_predict(m,X(te,:));
    y = Y(:,te);
    for k=1:numel(grid)
        a = s>=grid(k);
        a(m.fixed,:) = h(m.fixed,:);
        stats(:,k) = stats(:,k)+[nnz(a & y); nnz(a)];
    end
end
[~,i] = max(2*stats(1,:)./max(1,stats(2,:)+nnz(Y)));
threshold = grid(i);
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
        A = scatter_matrix(H,mu,W);
        [L,Tw] = whiten(G,o.gamma);
        if isempty(L)
            V = Tw*leading(Tw'*A*Tw,k);
        else
            V = L'\leading((L\A)/L',k);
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
