function [Yt,Conf,Z] = FSDR_predict(model,Xt)
%FSDR_PREDICT Apply a trained model to Nt rows without refitting.
%   Decisions and unbounded linear scores are both L-by-Nt. The optional
%   third output is the Nt-by-dimension design before adding the bias.
validateattributes(Xt,{'numeric','logical'},{'2d','real','finite'});
if size(Xt,2) ~= model.numFeatures
    error('FSDR:Features','Test and training feature counts must match.');
end
Xt = double(Xt);
if isfield(model,'columns') && ~isempty(model.columns)
    Xt = Xt(:,model.columns);
elseif model.reduced
    Xt = bsxfun(@minus,Xt*model.U,model.center*model.U);
end
Z = Xt;
Conf = bsxfun(@plus,model.W(:,2:end)*Z',model.W(:,1));
Yt = double(bsxfun(@ge,Conf,model.threshold));
% An unobserved class cannot be learned by changing the score cutoff.
if any(model.fixed)
    Yt(model.fixed,:) = repmat(model.value(model.fixed),1,size(Xt,1));
end
end
