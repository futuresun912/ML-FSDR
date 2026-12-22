function [rows,decisions,cutoffs,penalties] = benchmark_fsdr(mode,out)
%BENCHMARK_FSDR All eight methods on the same Enron folds.
%   From the project root, addpath('tests') and run benchmark_fsdr('fixed')
%   or use 'cv', 'holdout', 'balanced', 'selection', 'selection_holdout'
%   or 'selection_balanced'. Also supports 'jointcv' and 'selection_jointcv'.
%   A second argument writes a new fold CSV.
%   Column 8 gives the median threshold. The third and fourth outputs
%   give per-label cutoffs (L by 5 by method) and penalties (5 by method).
%   For the historical code, run 'baseline' from its own checkout with this
%   file's directory on the path. MLDA in that checkout requires pdist and
%   squareform. The current implementation has no such dependency.
if nargin<1, mode = 'fixed'; end
if nargin<2, out = ''; end
mode = validatestring(mode,{'fixed','cv','holdout','selection','selection_holdout','balanced','selection_balanced','jointcv','selection_jointcv','baseline'});
prior = path; previous = rng;
restorePath = onCleanup(@()path(prior)); %#ok<NASGU>
restoreRNG = onCleanup(@()rng(previous)); %#ok<NASGU>
here = fileparts(mfilename('fullpath'));
addpath(fullfile(pwd,'func'),fullfile(pwd,'eval'));
load(fullfile('data','enron.mat'),'data','target');
id = dlmread(fullfile(here,'enron_folds.csv'),',');
assert(size(data,1)==numel(id) && isequal(unique(id),(1:5)'));
opts = struct('gamma',1,'beta',0.5,'dim',50,...
    'optw',struct('k',10,'NeighborMode','KNN','WeightMode','Cosine'));
if strcmp(mode,'cv'), opts.threshold = 'cv'; end
if any(strcmp(mode,{'holdout','selection_holdout'})), opts.threshold = 'holdout'; end
if any(strcmp(mode,{'balanced','selection_balanced'})), opts.threshold = 'balanced'; end
if any(strcmp(mode,{'jointcv','selection_jointcv'})), opts.threshold = 'jointcv'; end
names = {'pca','opls','mlsi','hsl','lpp','cca','mlda','mddm'};
if any(strcmp(mode,{'selection','selection_holdout','selection_balanced','selection_jointcv'}))
    names = {'reader','reader_stable','mlsf'};
end
if ~isempty(out)
    if isfile(out), error('FSDR:Exists','Choose a new file.'); end
    f = fopen(out,'w'); assert(f>=0);
    cleanup = onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'algorithm,fold,seconds,exact,hamming,macro,micro,threshold\n');
end
rng(17,'twister');
opts.alg = 'pca';
FSDR(data(1:100,:),target(:,1:100),data(101:105,:),opts);
rows = zeros(5*numel(names),8);
if nargout>2, cutoffs=zeros(size(target,1),5,numel(names)); end
if nargout>3, penalties=zeros(5,numel(names)); end
if nargout>1, decisions = false(size(target,1),size(target,2),numel(names)); end
for j=1:numel(names)
    opts.alg = names{j};
    for i=1:5
        te = id==i; tr = ~te;
        t = tic;
        if strcmp(mode,'baseline')
            y = FSDR(data(tr,:),target(:,tr),data(te,:),opts);
            threshold = 0.5; penalty = 0.1;
        else
            [y,~,model] = FSDR(data(tr,:),target(:,tr),data(te,:),opts);
            threshold = model.threshold; penalty = model.lambda;
        end
        sec = toc(t);
        [e,h,a,b] = Evaluation(y,target(:,te));
        if nargout>1, decisions(:,te,j) = y; end
        if nargout>2, cutoffs(:,i,j)=threshold; end
        if nargout>3, penalties(i,j)=penalty; end
        row = (j-1)*5+i;
        rows(row,:) = [j i sec e h a b median(threshold)];
        if ~isempty(out)
            fprintf(f,'%s,%d,%.12g,%.15g,%.15g,%.15g,%.15g,%.15g\n',names{j},rows(row,2:end));
        end
    end
    summary = mean(rows(row-4:row,3:7),1);
    fprintf('%5s  %.3fs  Exact %.5f  Hamming %.5f  Macro %.5f  Micro %.5f\n',names{j},summary);
end
end
