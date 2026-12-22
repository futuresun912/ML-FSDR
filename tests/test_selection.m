function test_selection()
%TEST_SELECTION Check original-column selection and training-only calibration.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root,fullfile(root,'func'),fullfile(root,'eval'));
rng(88,'twister');
X=randn(67,18); Y=double(rand(14,67)<.24);
Y(1,:)=1; Y(2,:)=0; T=randn(7,18);
for name={'reader','reader_stable','mlsf'}
    o=struct('alg',name{1},'dim',6,'unlabeled',[]);
    if ~strcmp(o.alg,'mlsf'), o.unlabeled=randn(9,18); end
    start=rng;
    [idx,details]=FSDR_select(X,Y,o.alg,o.unlabeled);
    assert(isequal(sort(idx),(1:size(X,2))'));
    if strcmp(o.alg,'mlsf')
        assert(isequal(size(details.coefficients),[18 2]));
        assert(all(diff(details.scores(idx))<=0));
    end
    [a,b,m]=FSDR(X,Y,T,o); cols=idx(1:o.dim);
    assert(isequal(start,rng) && isequal(m.columns,cols));
    [~,expected]=BR(X(:,cols),Y,T(:,cols));
    assert(norm(b-expected,'fro')<1e-9 && nnz(m.U)==numel(cols));
    other=T; other(:,idx(7:end))=1e4;
    assert(isequal(a,FSDR_predict(m,other)));
    assert(all(a(1,:)==1) && all(a(2,:)==0));
end
% Recreate the single inner split. All candidates share the inner ranking.
o=struct('alg','reader','dim',6,'threshold','holdout');
start=rng; m=FSDR_fit(X,Y,o); assert(isequal(start,rng));
rng(17,'twister'); ix=randperm(size(X,1));
v=false(1,size(X,1)); v(ix(1:3:end))=true;
idx=FSDR_select(X(~v,:),Y(:,~v),'reader');
A=X(~v,idx(1:6)); T=X(v,idx(1:6));
best=-1;
for lambda=[.1 sum(A(:).^2)/6*[.01 .1 1 10]]
    [~,S]=BR(A,Y(:,~v),T,lambda);
    S(~any(Y(:,~v),2),:)=0; S(all(Y(:,~v),2),:)=1;
    for cut=.5:-.025:.05
        [e,h,f,u]=Evaluation(S>=cut,Y(:,v));
        val=e+h+f+u;
        if val>best, best=val; penalty=lambda; threshold=cut; end
    end
end
assert(abs(m.lambda-penalty)<1e-9 && m.threshold==threshold);
assert(isequal(FSDR_select(X,Y,'reader'),FSDR_select(X,Y)));
assert(isequal(m.columns,subset(X,Y,6)));
fprintf('PASS original feature budgets, masked prediction and holdout refitting.\n');
end

function cols=subset(X,Y,d)
order=FSDR_select(X,Y);
cols=order(1:d);
end

function reset_session(saved,state)
path(saved); rng(state);
end
