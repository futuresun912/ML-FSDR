function [order,info] = FSDR_select(X,Y,alg,unlabeled)
%FSDR_SELECT Rank original columns with READER or the MLSF selector.
%   order=FSDR_select(X,Y,'reader',U) uses labeled N-by-D X, binary L-by-N
%   Y and optional unlabeled training rows U. 'reader_stable' aggregates
%   two supervised rankings and dispersion. 'mlsf' returns a global order
%   by the row norms of the meta-label Lasso coefficients. For native
%   group-specific supports, inspect info.coefficients instead.
if nargin<3, alg='reader'; end
if nargin<4, unlabeled=[]; end
alg=validatestring(alg,{'reader','reader_stable','mlsf'});
validateattributes(X,{'numeric','logical'},{'2d','nonempty','real','finite'});
validateattributes(Y,{'numeric','logical'},{'2d','nonempty','real','binary','ncols',size(X,1)});
X=double(X); Y=double(Y);
switch alg
    case 'reader'
        [order,info]=READER_select(X,Y,unlabeled);
    case 'reader_stable'
        [order,info]=READER_stable(X,Y,unlabeled);
    case 'mlsf'
        if ~isempty(unlabeled)
            error('FSDR:Unlabeled','Only READER accepts extra unlabeled training rows.');
        end
        groups=ceil(size(Y,1)/10);
        membership=MLSF_META(X,Y,.8,.01,groups);
        [V,solver]=MLSF_LASSO(X,Y,groups,membership,.01,1,2000,true,true,true);
        scores=sqrt(sum(V.^2,2));
        [~,order]=sort(scores,'descend');
        info=struct('membership',membership,'coefficients',V,'scores',scores,'solver',solver);
end
order=order(:);
end
