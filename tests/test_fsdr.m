function test_fsdr()
%TEST_FSDR Algebraic and edge-case checks, no downloads or toolboxes.
before = rng; rngCleanup = onCleanup(@()rng(before)); %#ok<NASGU>
prior = path; pathCleanup = onCleanup(@()path(prior)); %#ok<NASGU>
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'func'),fullfile(root,'eval'));
test_fsdr_fast(); test_selection(); test_path(); test_balanced(); test_jointcv();
rng(43,'twister');
names = {'pca','mddm','mlsi','opls','cca','mlda','hsl','lpp'};
for shape = {[79 11],[29 57]}
    n = shape{1}(1); d = shape{1}(2);
    X = rand(n,d); T = rand(9,d);
    Y = double(rand(6,n)<0.4); Y(1,~any(Y,1)) = 1;
    graph = struct('k',4,'WeightMode','HeatKernel','t',1.2);
    o = struct('gamma',0.6,'beta',0.3,'dim',3,'optw',graph);
    for j=1:numel(names)
        o.alg = names{j};
        [y,s,m] = FSDR(X,Y,T,o);
        assert(isequal(size(y),[6,9]) && all(isfinite(s(:))));
        % Independently form the original full feature eigenproblem.
        [A,B,mu] = reference(X,Y,o);
        [V,D] = eig((A+A')/2,(B+B')/2);
        [~,order] = sort(abs(diag(D)),'descend');
        V = V(:,order(1:o.dim));
        V = bsxfun(@rdivide,V,sqrt(sum(V.^2,1)));
        assert(norm(V*V'-m.U*m.U','fro')<1e-6);
        Z = [ones(n,1) bsxfun(@minus,X,mu)*V];
        H = [ones(size(T,1),1) bsxfun(@minus,T,mu)*V];
        expected = (Y*Z)/(Z'*Z+0.1*eye(size(Z,2)))*H';
        assert(norm(s-expected,'fro')<1e-6);
        [yb,sb] = FSDR_predict(m,T(1,:));
        assert(isequal(yb,y(:,1)) && norm(sb-s(:,1))<1e-10);
        [ys,ss] = FSDR(sparse(X),sparse(Y),sparse(T),o);
        assert(isequal(ys,y) && norm(ss-s,'fro')<1e-6);
        assert(isequal(size(FSDR_predict(m,T([],:))),[6 0]));
    end
end
fprintf('PASS all eight objectives, dense and sparse, primal and wide.\n');

% Duplicate, constant and absent labels, empty sets and singular metrics.
X = [rand(27,4) ones(27,1)]; X(:,6) = X(:,2);
Y = double(rand(2,27)>0.5); Y(:,1:3) = 0;
Y = [Y;Y(1,:);zeros(1,27)];
for j=1:numel(names)
    opts = struct('alg',names{j},'dim',5,'gamma',0);
    [y,s,m] = FSDR(X,Y,X,opts);
    assert(all(isfinite(s(:))) && all(y(4,:)==0));
    assert(norm(s(1,:)-s(3,:))<1e-8);
    assert(m.dimension<=opts.dim);
    flat = FSDR_fit(sparse(0.1*ones(8,20)),Y(:,1:8),opts);
    assert(flat.dimension==0);
    [y,s] = FSDR(ones(8,20),zeros(3,8),zeros(4,20),opts);
    assert(~any(y(:)) && all(isfinite(s(:))));
end
% Nonpositive dimensions and no compression use BR on the original inputs.
for d=[0 6 100]
    [y,s,m] = FSDR(X,Y,X,struct('dim',d,'lambda',uint8(2)));
    [yb,sb] = BR(X,Y,X,2);
    assert(~m.reduced && isequal(y,yb) && norm(s-sb,'fro')<1e-9);
end
[~,s] = BR(X(1:3,:),Y(:,1:3),X);
Z = [ones(size(X,1),1) X];
expected = Y(:,1:3)*Z(1:3,:)/(Z(1:3,:)'*Z(1:3,:)+0.1*eye(size(Z,2)))*Z';
assert(norm(s-expected,'fro')<1e-10);
[y,s] = FSDR(X,Y,X,struct('threshold',[0.2;0.3;0.4;0.5]));
assert(isequal(y(1:3,:),double(bsxfun(@ge,s(1:3,:),[0.2;0.3;0.4]))));
assert(isequal(FSDR(zeros(1,5),[0;1],ones(3,5),struct('dim',2)),[0 0 0;1 1 1]));
fprintf('PASS rank deficiency, constant labels, custom cutoffs and dual BR.\n');

% KNN defaults preserve historical ties. strictK excludes self first.
P = [1 0;1 0;1 0;1 0;0 1];
opt = struct('k',1,'WeightMode','Cosine');
W = fsdr_graph(P,opt);
assert(isequal(full(W),full(constructW(P,opt))));
opt.strictK = true; W = fsdr_graph(P,opt);
assert(isequal(W,W') && nnz(diag(W))==0 && nnz(W)==6);
for wt={'Binary','HeatKernel','Cosine'}
    opt.WeightMode = wt{1};
    for k=[0,1,20]
        opt.k = k; W = fsdr_graph(sparse(P),opt);
        assert(all(isfinite(nonzeros(W))) && isequal(W,W') && nnz(diag(W))==0);
    end
end
% An eigs problem on a tall sparse matrix and a scalar wide test query.
m = FSDR_fit(sparse(rand(199,137)<0.03),double(rand(3,199)>0.3),struct('dim',4));
assert(m.dimension==4 && isequal(size(FSDR_predict(m,ones(1,137))),[3 1]));
% Reconstruct all inner training/test splits and the threshold independently.
o = struct('alg','opls','dim',2,'threshold','cv');
state = rng;
m = FSDR_fit(X,Y,o);
assert(isequal(state,rng));
rng(17,'twister'); id = zeros(1,27); id(randperm(27)) = mod(0:26,3)+1;
scores = zeros(size(Y)); o.threshold = 0.5;
for i=1:3
    te = id==i; tr = ~te;
    [~,scores(:,te)] = FSDR(X(tr,:),Y(:,tr),X(te,:),o);
end
grid = 0.5:-0.025:0.05;
values = arrayfun(@(v)Micro_F1(Y,scores>=v),grid);
[~,idx] = max(values);
assert(m.threshold==grid(idx));
[e,h,a,b] = Evaluation(zeros(3,7),sparse(3,7));
assert(isequal([e h a b],[1 1 0 0]));
[e,h,a,b] = Evaluation([1 1 0;0 1 1],[1 0 0;0 1 0]);
assert(norm([e h a b]-[1/3 4/6 2/3 2/3])<1e-12);
must_fail(@()FSDR(X,Y',X,o));
must_fail(@()FSDR(X,Y,X(:,1:3),o));
must_fail(@()FSDR(X,2*Y,X,o));
must_fail(@()FSDR(X,Y,X,struct('lambda',0)));
must_fail(@()FSDR(X,Y,X,struct('alg','typo')));
must_fail(@()FSDR(X,Y,X,struct('dim',1.5)));
must_fail(@()FSDR(X,Y,X,struct('threshold',[1 2])));
fprintf('PASS graph ties, iterative eigensolver, calibration, metrics and validation.\n');
end

function [A,B,mu] = reference(X,Y,o)
n = size(X,1); d = size(X,2);
mu = mean(X,1); H = bsxfun(@minus,X,mu);
J = bsxfun(@minus,Y',mean(Y',1));
G = H'*H; F = H'*J; B = G+o.gamma*eye(d);
switch o.alg
    case 'pca'
        A = G; B = eye(d);
    case 'mddm'
        A = F*F'; B = eye(d);
    case 'opls'
        A = F*F';
    case 'mlsi'
        A = (1-o.beta)*G*G+o.beta*(F*F');
    case 'cca'
        A = F*pinv(J'*J)*F';
    case 'mlda'
        Q = bsxfun(@rdivide,Y,sqrt(sum(Y.^2,2)));
        M = Y'*(Q*Q');
        Z = bsxfun(@rdivide,M,sum(Y,1)');
        mu = sum(M'*X,1)/sum(M(:));
        H = bsxfun(@minus,X,mu);
        A = H'*Z*diag(1./sum(Z,1))*Z'*H;
        B = H'*diag(sum(Z,2))*H+o.gamma*eye(d);
    case {'hsl','lpp'}
        if strcmp(o.alg,'hsl'), S = Y'; else, S = X; end
        W = zeros(n);
        for i=1:n
            distances = sum(bsxfun(@minus,S,S(i,:)).^2,2);
            [~,order] = sort(distances);
            ids = order(1:o.optw.k+1);
            W(i,ids) = exp(-distances(ids)/(2*o.optw.t^2));
            W(i,i) = 0;
        end
        W = max(W,W'); D = diag(sum(W,1));
        if strcmp(o.alg,'hsl')
            A = H'*sqrt(D)*W*sqrt(D)*H;
        else
            A = H'*W*H;
            B = H'*D*H+o.gamma*eye(d);
        end
end
end

function must_fail(fun)
try
    fun();
catch
    return
end
error('FSDR:Test','Expected invalid input to raise an error.');
end
