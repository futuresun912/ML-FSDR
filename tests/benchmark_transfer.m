function results = benchmark_transfer(mlcRoot,out,modes)
%BENCHMARK_TRANSFER Optional transfer check on six MLC_Matlab datasets.
%   R = benchmark_transfer('../MLC_Matlab') uses only its data directory.
%   Supply an existing output directory to write transfer.csv and transfer.mat.
%   Optional modes default to holdout, balanced, jointcv.
%   results(i).metrics indexes [metric, fold, algorithm, mode]. Decisions
%   are [label, test row, algorithm, mode] in original row order, excluding
%   the predefined image training rows (fold 0). No external code is loaded.
if nargin<2, out = ''; end
root = fileparts(fileparts(mfilename('fullpath')));
prior = path; state = rng;
restorePath = onCleanup(@()path(prior)); %#ok<NASGU>
restoreRNG = onCleanup(@()rng(state)); %#ok<NASGU>
addpath(root,fullfile(root,'func'),fullfile(root,'eval'));
datasets = {'flags','emotions','image','CAL500','yeast','scene'};
algorithms = {'pca','opls','mlsi','hsl','lpp','cca','mlda','mddm'};
if nargin<3, modes = {'holdout','balanced','jointcv'}; end
if ~iscellstr(modes) || isempty(modes) || ~isvector(modes) || ... %#ok<ISCLSTR>
        ~all(ismember(modes,{'holdout','balanced','jointcv'})) || numel(unique(modes))~=numel(modes)
    error('FSDR:Modes','Specify distinct calibration modes in a cell array.');
end
if ~isempty(out)
    csv = fullfile(out,'transfer.csv'); mat = fullfile(out,'transfer.mat');
    if isfile(csv) || isfile(mat), error('FSDR:Exists','Choose a new output directory.'); end
    f = fopen(csv,'w'); assert(f>=0);
    cleanup = onCleanup(@()fclose(f)); %#ok<NASGU>
    fprintf(f,'dataset,algorithm,mode,fold,dim,seconds,exact,hamming,macro,micro,threshold,lambda\n');
end
for i=1:numel(datasets)
    name = datasets{i};
    d = load(fullfile(mlcRoot,'data',[name '.mat']));
    rng(73,'twister');
    if strcmp(name,'image')
        X = [d.train_data;d.test_data];
        Y = [d.train_target d.test_target]>0;
        fold = [zeros(1,size(d.train_data,1)) ones(1,size(d.test_data,1))];
    else
        X = d.data; Y = d.target;
        n = size(X,1);
        fold = zeros(1,n); fold(randperm(n)) = mod(0:n-1,5)+1;
    end
    assert(size(X,1)==size(Y,2) && size(X,1)==numel(fold));
    opts.dim = min(50,floor(size(X,2)/2));
    K = max(fold); A = numel(algorithms); M = numel(modes); L = size(Y,1);
    metrics = zeros(5,K,A,M);
    decisions = false(L,nnz(fold),A,M);
    cutoffs = zeros(L,K,A,M); penalties = zeros(K,A,M);
    for j=1:A
        opts.alg = algorithms{j};
        for k=1:K
            te = fold==k;
            for b=1:M
                opts.threshold = modes{b};
                t = tic;
                [y,~,model] = FSDR(X(~te,:),Y(:,~te),X(te,:),opts);
                sec = toc(t);
                [e,h,a,u] = Evaluation(y,Y(:,te));
                metrics(:,k,j,b) = [sec;e;h;a;u];
                decisions(:,te(fold>0),j,b) = y;
                cutoffs(:,k,j,b) = model.threshold;
                penalties(k,j,b) = model.lambda;
                if ~isempty(out)
                    fprintf(f,'%s,%s,%s,%d,%d,%.12g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g\n',...
                        name,opts.alg,opts.threshold,k,opts.dim,sec,e,h,a,u,median(model.threshold),model.lambda);
                end
            end
        end
    end
    results(i) = struct('dataset',name,'fold',fold,'dim',opts.dim,... %#ok<AGROW>
        'algorithms',{algorithms},'modes',{modes},'metrics',metrics,...
        'decisions',decisions,'cutoffs',cutoffs,'penalties',penalties);
    for b=1:M
        summary = mean(reshape(metrics(:,:,:,b),5,[]),2);
        fprintf('%s %s %.3fs Exact %.5f Hamming %.5f Macro %.5f Micro %.5f\n',...
            name,modes{b},summary);
    end
end
if ~isempty(out), save(mat,'results','-v7'); end
end
