function test_path()
%TEST_PATH Check nonmonotone budgets, wide systems, sparse input and full D.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root);
rng(244,'twister');
X=randn(32,43); X(:,4)=X(:,2); T=randn(5,43);
Y=double(rand(12,32)<.31); Y(1,:)=1; Y(2,:)=0;
budgets=[31;1;8;32;34;43;1]; before=rng;
for alg={'reader','reader_stable','mlsf'}
    U=X(1:2,:)+.13;
    if strcmp(alg{1},'mlsf'), U=[]; end
    [models,idx]=FSDR_path(sparse(X),sparse(Y),budgets,alg{1},U,2);
    assert(isequal(size(models),size(budgets)));
    for j=1:numel(budgets)
        opts=struct('dim',budgets(j),'alg',alg{1},'lambda',2,'unlabeled',U);
        [ref,score]=FSDR(sparse(X),sparse(Y),T,opts);
        [a,b]=FSDR_predict(models{j},sparse(T));
        assert(isequal(a,ref) && norm(b-score,'fro')<1e-9);
        if opts.dim<size(X,2), assert(isequal(models{j}.columns,idx(1:opts.dim))); end
    end
end
assert(isequal(rng,before));
for q={0,[],1.3,NaN,44}
    failed=false;
    try
        FSDR_path(X,Y,q{1});
    catch
        failed=true;
    end
    assert(failed);
end
fprintf('PASS shared ranking and nested ridge fits including full and wide budgets.\n');
end

function reset_session(saved,state)
path(saved); rng(state);
end
