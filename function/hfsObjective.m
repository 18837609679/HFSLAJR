function [J,gap,G,u] = hfsObjective(W,M,X,Y,B,omega,Q,parent,nodes,lambda,mu,alpha,beta)
% Full objective and gradient of the smooth part at one joint iterate.
J = 0;
gap = inf(size(parent));
u = cell(size(W)); G = u; U = u; eigval = u;
if alpha>0
    parents = unique(parent(nodes));
    for p = parents(parents>0)
        [V,S,~] = svd(W{p},'econ');
        r = min(size(W{p}));
        U{p} = V(:,1:r);
        u{p} = V(:,1);
        e = diag(S(1:r,1:r)).^2;
        eigval{p} = e;
        if size(V,1)>1
            gap(p) = e(1);
            if r>1, gap(p) = e(1)-e(2); end
        end
        if gap(p)<=0 || ~isfinite(e(1))
            J = Inf;
            return
        end
    end
end

for i = nodes
    V = W{i};
    residual = X{i}*V-Y{i}-B{i}.*M{i};
    QV = Q{i}*V;
    J = J + sum((omega{i}.*residual).^2,'all') + lambda*sum(sqrt(sum(V.^2,2))) ...
          + mu*sum(sum(V.*QV));
    p = parent(i);
    if p>0 && alpha>0
        F = V-u{p}*(u{p}'*V);
        J = J + alpha*sum(F.^2,'all');
    end
    siblings = nodes(parent(nodes)==p & nodes~=i);
    for j = siblings(siblings>i)       % beta once per unordered pair
        J = J + beta*sum((W{j}'*V).^2,'all');
    end
    if nargout<3, continue; end
    g = 2*X{i}'*(omega{i}.^2.*residual) + 2*mu*QV;
    if p>0 && alpha>0, g = g + 2*alpha*F; end
    for j = siblings
        g = g + 2*beta*W{j}*(W{j}'*V);
    end

    % Differentiate the parent projector through all its direct children.
    children = nodes(parent(nodes)==i);
    if alpha>0 && ~isempty(children) && size(V,1)>1
        a = u{i};
        h = zeros(size(a));
        for j = children
            h = h + W{j}*(W{j}'*a);
        end
        L = U{i}(:,2:end);
        e = eigval{i};
        b = zeros(size(a));
        if ~isempty(L), b = L*((L'*h)./(e(1)-e(2:end))); end
        if size(U{i},2)<numel(a)      % zero eigenspace omitted by thin SVD
            b = b + (h-U{i}*(U{i}'*h))/e(1);
        end
        g = g - 2*alpha*(b*(a'*V)+a*(b'*V));
    end
    G{i} = g;
end
end
