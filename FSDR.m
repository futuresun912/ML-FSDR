function [Yt,Conf,model] = FSDR(X,Y,Xt,opts)
%FSDR Reduce training features and predict multiple binary labels.
%   Yt = FSDR(X,Y,Xt,opts) keeps the original L-by-N label convention.
%   [Yt,Conf,model] also returns ridge scores and the reusable fitted model.
%   Use FSDR_fit and FSDR_predict to serve multiple independent test sets.
%   See README.md for the eight objectives and all options.
if nargin < 4, opts = struct(); end
model = FSDR_fit(X,Y,opts);
[Yt,Conf] = FSDR_predict(model,Xt);
end
