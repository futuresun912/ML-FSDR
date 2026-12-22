function value = Exact_match(Pre_Labels,test_target)
%EXACT_MATCH Fraction of columns with the complete label vector correct.
value = 1-nnz(any(Pre_Labels~=test_target,1))/size(test_target,2);
end
