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
        sq = full(sum(F.^2,2));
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
sq = full(sum(X.^2,2));
norms = sqrt(max(1e-14,sq));
idx = zeros(n,k); value = ones(n,k);
% Each dense distance or similarity block contains at most 2^20 entries
% unless a single row is larger. Only the selected edges survive the block.
block = max(1,floor(2^20/n));
for first=1:block:n
    ix = (first:min(n,first+block-1))';
    m = numel(ix);
    S = full(X(ix,:)*X');
    if cosine && o.bNormalized
        D = -S;
    else
        D = max(0,bsxfun(@plus,sq(ix),sq')-2*S);
    end
    if o.strictK && o.k>0, D((1:m)'+(ix-1)*m) = Inf; end
    if k > 24
        [dist,j] = sort(D,2,'ascend');
        j = j(:,1:k); dist = dist(:,1:k);
    else
        j = zeros(m,k); dist = j;
        for t=1:k
            [dist(:,t),j(:,t)] = min(D,[],2);
            D((1:m)'+(j(:,t)-1)*m) = Inf;
        end
    end
    idx(ix,:) = j;
    if cosine
        pos = bsxfun(@plus,(1:m)',(j-1)*m);
        a = reshape(S(pos),m,k);
        if ~o.bNormalized
            a = a./bsxfun(@times,norms(ix),reshape(norms(j),m,k));
        end
        value(ix,:) = a;
    elseif strcmp(weight,'HeatKernel')
        value(ix,:) = exp(-dist/(2*o.t^2));
    end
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
