function [ExactM,HamS,MacroF1,MicroF1] = Evaluation(Pre_Labels,test_target)
%EVALUATION Exact match, Hamming accuracy, positive-class macro and micro F1.
%   Both arguments are L-by-N. Empty F1 denominators contribute zero.
if ~isequal(size(Pre_Labels),size(test_target)) || isempty(test_target)
    error('Evaluation:Size','Use two equally sized nonempty label matrices.');
end
validateattributes(Pre_Labels,{'numeric','logical'},{'2d','binary','real'});
validateattributes(test_target,{'numeric','logical'},{'2d','binary','real'});
bad = Pre_Labels ~= test_target;
ExactM = 1-nnz(any(bad,1))/size(test_target,2);
HamS = 1-nnz(bad)/numel(test_target);
tp = full(sum(Pre_Labels & test_target,2));
den = full(sum(Pre_Labels,2))+full(sum(test_target,2));
MacroF1 = mean(2*tp./max(den,1));
MicroF1 = 2*sum(tp)/max(sum(den),1);
end
