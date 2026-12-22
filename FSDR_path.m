function [models,order] = FSDR_path(X,Y,budgets,alg,unlabeled,lambda)
%FSDR_PATH Train fixed-threshold BR models on nested original columns.
%   models=FSDR_path(X,Y,[25 50 100],'reader_stable') ranks only once.
%   Use FSDR_predict(models{j},T) on test rows in original column order.
%   Optional unlabeled training rows for READER and ridge penalty (0.1).
%   Each budget is an integer in 1:D. The order and shape of budgets
%   are preserved. A full budget uses all columns in their original order.
if nargin<4, alg='reader'; end
if nargin<5, unlabeled=[]; end
if nargin<6, lambda=.1; end
[n,d]=size(X);
validateattributes(budgets,{'numeric'},{'vector','nonempty','integer','positive','finite','real','<=',d});
validateattributes(lambda,{'numeric'},{'scalar','real','positive','finite'});
alg=validatestring(alg,{'reader','reader_stable','mlsf'});
budgets=double(budgets); lambda=double(lambda);
order=FSDR_select(X,Y,alg,unlabeled);
Y=double(Y); X=double(X);
count=full(sum(Y,2));
models=cell(size(budgets));
folder=fullfile(fileparts(mfilename('fullpath')),'func');
if ~strcmp(which('BR'),fullfile(folder,'BR.m'))
    before=path;
    restore=onCleanup(@()path(before)); %#ok<NASGU>
    addpath(folder);
    if ~strcmp(which('BR'),fullfile(folder,'BR.m'))
        error('FSDR:Path','Another BR.m takes precedence. Run from the ML-FSDR root.');
    end
end
% For nested designs, leading Cholesky blocks and forward substitutions
% are exactly the ones for smaller systems. Limit storage to min(n,d+1).
narrow=budgets(budgets<n & budgets<d);
R=[];
if ~isempty(narrow)
    A=[ones(n,1) X(:,order(1:max(narrow)))];
    G=full(A'*A); stride=size(G,1)+1;
    G(1:stride:end)=G(1:stride:end)+lambda;
    [R,flag]=chol(G);
    if flag==0, B=R'\full(A'*Y'); else, R=[]; end
    clear G A
end
for j=1:numel(budgets)
    k=budgets(j); cols=order(1:k);
    if k==d
        cols=[]; U=[]; mu=[];
    else
        U=sparse(cols,1:k,1,d,k); mu=sparse(1,d);
    end
    if k<n && k<d && ~isempty(R)
        q=1:k+1;
        W=(R(q,q)\B(q,:))';
    else
        % For wide budgets the sample-space Gram matrix gains a block
        % of outer products, so leading blocks are no longer shared.
        if k==d, Z=X; else, Z=X(:,cols); end
        [~,~,W]=BR(Z,Y,zeros(0,k),lambda);
    end
    models{j}=struct('alg',alg,'numFeatures',d,'reduced',k<d,'center',mu,...
        'U',U,'W',W,'columns',cols,'lambda',lambda,'threshold',.5,...
        'fixed',count==0 | count==n,'value',double(count==n),'dimension',k);
end
end
