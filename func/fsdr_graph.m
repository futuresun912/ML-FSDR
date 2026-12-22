function W = fsdr_graph(X,o)
%FSDR_GRAPH Symmetric neighbor weights for the LPP and HSL objectives.
%   KNN follows constructW's Euclidean neighbor convention with optional
%   cosine reweighting. Compute distances in blocks and reuse inner products.
%   For supervised graphs delegate to the supplied Deng Cai implementation.
X = double(X); n = size(X,1);
if ~isfield(o,'NeighborMode'), o.NeighborMode = 'KNN'; end
if ~isfield(o,'WeightMode'), o.WeightMode = 'HeatKernel'; end
mode = validatestring(o.NeighborMode,{'KNN','Supervised'});
weight = validatestring(o.WeightMode,{'Binary','Cosine','HeatKernel'});
if isfield(o,'bTrueKNN') && o.bTrueKNN
    error('FSDR:Graph','The projection requires symmetric neighbor weights.');
end
if isfield(o,'gnd') && numel(o.gnd)~=n
    error('FSDR:Graph','Expected one group per training example.');
end
if ~isfield(o,'strictK'), o.strictK = false; end
if ~isfield(o,'bSelfConnected'), o.bSelfConnected = false; end
if ~isfield(o,'bNormalized'), o.bNormalized = false; end
if ~isfield(o,'k'), o.k = 5*strcmp(mode,'KNN'); end
validateattributes(o.k,{'numeric'},{'scalar','finite','real','integer','nonnegative'});
o.k = double(o.k);
if strcmp(weight,'HeatKernel')
    if ~isfield(o,'t')
        % Deterministic sample and bounded work arrays. No randsample.
        m = min(n,3000); F = X(round(linspace(1,n,m)),:);
        sq = full(sum(F.*F,2));
        total = 0;
        for start=1:128:m
            ix = start:min(start+127,m);
            D = bsxfun(@plus,sq(ix),sq')-2*full(F(ix,:)*F');
            total = total+sum(sqrt(max(D(:),0)));
        end
        o.t = total/(m*m);
        if o.t==0, o.t = 1; end
    end
    validateattributes(o.t,{'numeric'},{'scalar','finite','positive','real'});
    o.t = double(o.t);
end
if strcmp(mode,'Supervised') || (isfield(o,'bSemiSupervised') && o.bSemiSupervised)
    if ~isfield(o,'gnd'), error('FSDR:Graph','Provide optw.gnd for supervised weights.'); end
    o.gnd = o.gnd(:);
    W = constructW(X,o);
else
    W = neighbors(X,o,weight);
end
% Zero cosine similarities between empty rows and clip negative affinities
% so that degrees and the LPP metric are nonnegative.
W = max(W,0);
if any(~isfinite(nonzeros(W))), error('FSDR:Graph','Nonfinite weights.'); end
end

function W = neighbors(X,o,weight)
n = size(X,1);
% Legacy behavior selects k+1 candidates before removing the self edge.
% On identical rows a self index can lose a tie. strictK excludes it first.
if o.strictK, k = min(n-1,o.k); else, k = min(n,o.k+1); end
if o.k==0, k = n; end
cosine = strcmp(weight,'Cosine');
sq = full(sum(X.*X,2));
norms = sqrt(max(1e-14,sq));
% Repeated binary label vectors are common in HSL. Reuse only the query.
% All n candidates remain in training order so distance ties resolve exactly
% as before. strictK needs a distinct excluded index for every query.
query = (1:n)';
map = [];
if ~o.strictK && n>=128 && k<n && size(X,2)<=128 && ...
        numel(X)<=2^21 && nnz(X)==nnz(X==1)
    [~,query,map] = unique(full(X),'rows');
end
nq = numel(query);
idx = zeros(nq,k); value = ones(nq,k);
% Keep distances for one query contiguous. Each work block has at most
% 2^20 entries unless even a single row has more candidate neighbors.
block = max(1,floor(2^20/n));
for first=1:block:nq
    rows = first:min(nq,first+block-1);
    ix = query(rows);
    m = numel(ix);
    S = full(X*X(ix,:)');
    if cosine && o.bNormalized
        D = -S;
    else
        D = max(0,bsxfun(@plus,sq,sq(ix)')-2*S);
    end
    offsets = (0:m-1)*n;
    if o.strictK && o.k>0, D(ix'+offsets) = Inf; end
    if k > 24
        [dist,j] = sort(D,1,'ascend');
        j = j(1:k,:); dist = dist(1:k,:);
    else
        j = zeros(k,m); dist = j;
        for t=1:k
            [dist(t,:),j(t,:)] = min(D,[],1);
            D(j(t,:)+offsets) = Inf;
        end
    end
    idx(rows,:) = j';
    if cosine
        pos = bsxfun(@plus,j,offsets);
        a = reshape(S(pos),k,m);
        if ~o.bNormalized
            a = a./bsxfun(@times,reshape(norms(j),k,m),norms(ix)');
        end
        value(rows,:) = a';
    elseif strcmp(weight,'HeatKernel')
        value(rows,:) = exp(-dist'/(2*o.t^2));
    end
end
if ~isempty(map)
    idx = idx(map,:); value = value(map,:);
end
W = sparse(repmat((1:n)',k,1),idx(:),value(:),n,n);
W = W-spdiags(diag(W),0,n,n);
if o.bSelfConnected
    if cosine
        diagW = double(sq>0);
    else
        diagW = ones(n,1);
    end
    W = W+spdiags(diagW,0,n,n);
end
W = max(W,W');
end
