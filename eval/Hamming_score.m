function value = Hamming_score(Pre_Labels,test_target)
%HAMMING_SCORE Fraction of all label decisions that are correct.
value = 1-nnz(Pre_Labels~=test_target)/numel(test_target);
end
