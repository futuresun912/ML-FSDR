function value = Macro_F1(test_targets,predict_targets)
%MACRO_F1 Average positive-class F1 across rows, counting empty rows as zero.
a = test_targets==1; b = predict_targets==1;
den = full(sum(a,2))+full(sum(b,2));
value = mean(2*full(sum(a & b,2))./max(1,den));
end
