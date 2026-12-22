function [Yt,Conf,W] = BR(X,Y,Xt,lambda)
%BR Multi-output ridge binary relevance, including the penalized intercept.
%   [Yt,Conf,W] = BR(X,Y,Xt,lambda). Default lambda = 0.1.
%   Rows of X and Xt are examples. Labels, predictions and scores are L-by-N.
if nargin < 4, lambda = 0.1; end
validateattributes(lambda,{'numeric'},{'scalar','positive','real','finite'});
validateattributes(X,{'numeric','logical'},{'2d','finite','real'});
validateattributes(Xt,{'numeric','logical'},{'2d','finite','real'});
validateattributes(Y,{'numeric','logical'},{'2d','nonempty','binary','real'});
n = size(X,1); p = size(X,2)+1;
if size(Y,2) ~= n || size(Xt,2) ~= p-1
    error('BR:Size','Expected X (N by D), Y (L by N), Xt (Nt by D).');
end
lambda = double(lambda);
Y = double(Y);
X = [ones(n,1) double(X)];
% One small positive definite system for all labels. Never construct
% a feature-by-feature Gram matrix for the wide case.
if p <= n
    G = full(X'*X);
    G(1:p+1:end) = G(1:p+1:end)+lambda;
    W = (G\full(X'*Y'))';
else
    G = full(X*X');
    G(1:n+1:end) = G(1:n+1:end)+lambda;
    W = (G\full(Y'))'*X;
end
Conf = bsxfun(@plus,W(:,2:end)*double(Xt)',W(:,1));
Yt = double(Conf >= 0.5);
end
