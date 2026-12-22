function [elapsed,pred,orders]=benchmark_path()
%BENCHMARK_PATH Compare standalone models and one ranking per training fold.
root=fileparts(fileparts(mfilename('fullpath')));
before=path; state=rng;
restore=onCleanup(@()reset_session(before,state)); %#ok<NASGU>
addpath(root,fullfile(root,'func'));
load(fullfile(root,'data','enron.mat'),'data','target');
fold=dlmread(fullfile(root,'tests','enron_folds.csv'),',');
names={'reader','reader_stable','mlsf'};
budgets=[50 100 200 400];
elapsed=zeros(5,2,numel(names));
orders=zeros(size(data,2),5,numel(names));
pred=false(size(target,1),size(target,2),numel(budgets),numel(names));
for j=1:numel(names)
    for i=1:5
        te=fold==i; X=data(~te,:); Y=target(:,~te); T=data(te,:);
        h=cell(2,numel(budgets)); models=cell(1,numel(budgets));
        for mode=circshift([1 2],[0 mod(i+j,2)])
            timer=tic;
            if mode==1
                for k=1:numel(budgets)
                    opts=struct('alg',names{j},'dim',budgets(k));
                    models{k}=FSDR_fit(X,Y,opts);
                end
            else
                [models,orders(:,i,j)]=FSDR_path(X,Y,budgets,names{j});
            end
            for k=1:numel(budgets)
                h{mode,k}=FSDR_predict(models{k},T);
            end
            elapsed(i,mode,j)=toc(timer);
        end
        for k=1:numel(budgets)
            assert(isequal(h{1,k},h{2,k}));
            pred(:,te,k,j)=h{2,k};
        end
    end
    t=sum(elapsed(:,:,j),1);
    fprintf('%s  separate %.4fs  path %.4fs  %.2fx\n',names{j},t(1),t(2),t(1)/t(2));
end
end

function reset_session(before,state)
path(before); rng(state);
end
