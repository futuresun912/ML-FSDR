function value = Micro_F1(test_targets,predict_targets)
%MICRO_F1 Positive-class micro F1. Empty denominators contribute zero.
a = test_targets==1; b = predict_targets==1;
value = 2*nnz(a & b)/max(1,nnz(a)+nnz(b));
end
