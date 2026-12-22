% Toolbox-free Enron demonstration, retaining the original result variables.
% Run from the project root. Change opts.alg to use any of the eight methods.
root = fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'func'),fullfile(root,'eval'));
dataset = 'enron';
load(fullfile(root,'data',[dataset '.mat']),'data','target');
opts = struct('alg','pca','dim',50,'gamma',1,'beta',0.5);
opts.optw = struct('k',10,'NeighborMode','KNN','WeightMode','Cosine');
% opts.threshold = 'cv';  % optional inner micro-F1 calibration
numFold = 5;
indices = dlmread(fullfile(root,'tests','enron_folds.csv'),',');
Results = zeros(5,numFold);
for i=1:numFold
    test = indices==i; train = ~test;
    timer = tic;
    Pre_Labels = FSDR(data(train,:),target(:,train),data(test,:),opts);
    Results(1,i) = toc(timer);
    [ExactM,HamS,MacroF1,MicroF1] = Evaluation(Pre_Labels,target(:,test));
    Results(2:end,i) = [ExactM;HamS;MacroF1;MicroF1];
end
meanResults = mean(Results,2);
stdResults = std(Results,0,2)/sqrt(numFold); % standard error as in the original
names = {'Time (s)','ExactMatch','HammingScore','MacroF1','MicroF1'};
fprintf('%s / %s, %d folds\n%-15s %10s %10s\n',dataset,opts.alg,numFold,'Metric','Mean','SE');
for i=1:numel(names)
    fprintf('%-15s %10.6f %10.6f\n',names{i},meanResults(i),stdResults(i));
end
