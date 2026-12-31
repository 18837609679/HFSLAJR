function [feature,obj,W,M] = HFSLAJR(X,y,tree,lambda,mu,alpha,beta,T,seed)
% Each feature{i} ranks all columns at node i. obj(1) is the initial loss.
delta = 1e-5;
tol = 1e-6;
parent = double(tree(:,1))';
nodes = find(~cellfun(@isempty,y));
[~,order] = sort(tree(nodes,2));
nodes = nodes(order);
d = size(X{nodes(1)},2);
I = eye(d);
depth = double(tree(:,2));
maxDepth = 1 + max(depth(nodes));
stream = RandStream('mt19937ar','Seed',seed);
W = cell(size(y)); M = W; Y = W; B = W; omega = W; bound = W;
Q = W; base = W; H = W; Z = W; feature = W;
assert(lambda>0 && all([mu alpha beta]>=0) && T>=1 && T==fix(T),'Invalid parameters.')

for i = nodes
    [~,~,c] = unique(y{i});
    n = numel(c);
    k = max(c);
    Y{i} = full(sparse(1:n,c,1,n,k));
    B{i} = 2*Y{i}-1;
    count = sum(Y{i},1);
    ratio = (n/k)./count;

    % Normalized log loss weights and depth-adaptive dragging bounds.
    w = log1p(ratio);
    w = w/sum((count/n).*w);
    omega{i} = sqrt(reshape(w(c),[],1));
    bound{i} = 0.5*(1+(maxDepth-depth(i))/maxDepth)*max(1+log(ratio),delta);

    % Squared local correlations. Constant columns contribute zero.
    A = X{i}-mean(X{i},1);
    scale = sqrt(sum(A.^2,1));
    A(:,scale>0) = A(:,scale>0)./scale(scale>0);
    A(:,scale==0) = 0;
    C = A'*A;
    Q{i} = ((C+C')/2).^2 + delta*I;
    R = X{i}'*(omega{i}.^2.*X{i}) + mu*Q{i};
    base{i} = (R+R')/2;
    W{i} = 0.01*randn(stream,d,k);
    M{i} = zeros(n,k);
end

evaluate = @(V,D) hfsObjective(V,D,X,Y,B,omega,Q,parent,nodes,lambda,mu,alpha,beta);
[value,gap,G,u] = evaluate(W,M);
assert(isfinite(value),'Invalid initial objective or repeated leading eigenvalue.')
obj = zeros(T+1,1);
obj(1) = value;
for t = 1:T
    % Freeze all node matrices at the same iterate.
    rho = zeros(size(parent));
    for i = nodes
        rho(i) = norm(shrink(W{i}-G{i},lambda)-W{i},'fro');
        rows = sqrt(sum(W{i}.^2,2));
        R = base{i} + diag(lambda./(2*max(rows,delta)));
        p = parent(i);
        if p>0 && alpha>0
            R = R + alpha*(I-u{p}*u{p}');
        end
        for j = nodes(parent(nodes)==p & nodes~=i)
            R = R + beta*(W{j}*W{j}');
        end
        H{i} = R+R';
    end

    % Two row-wise proximal steps and one common backtracking step.
    accepted = false;
    tau = 1;
    for attempt = 1:80
        change = 0;
        for i = nodes
            U = shrink(W{i}-tau*G{i},tau*lambda);
            L = chol(I+tau*H{i},'lower');
            direction = L'\(L\(U-W{i}));
            Z{i} = shrink(W{i}-tau*(G{i}+H{i}*direction),tau*lambda);
            change = change + sum((Z{i}-W{i}).^2,'all');
        end
        if change==0 && norm(rho)>tol, error('Numerical stall.'); end
        [trial,newGap] = evaluate(Z,M);
        if isfinite(trial) && all(newGap>=gap/2) && trial<=value-1e-4*change/(2*tau)
            accepted = true;
            break
        end
        tau = tau/2;
    end
    if ~accepted, error('No acceptable joint step in 80 trials.'); end

    % Commit all coefficients, then project the dragging variables.
    W = Z;
    dm = 0;
    for i = nodes
        next = min(max(B{i}.*(X{i}*W{i}-Y{i}),0),bound{i});
        dm = dm + norm(next-M{i},'fro')^2;
        M{i} = next;
    end
    [value,gap,G,u] = evaluate(W,M);
    assert(isfinite(value) && value<=trial,'The projection failed to decrease the objective.')
    obj(t+1) = value;
    if norm(rho)<=tol && sqrt(dm)<=tol && (obj(t)-value)/max(1,abs(obj(t)))<=tol
        break
    end
end
obj = obj(1:t+1);
for i = nodes
    [~,feature{i}] = sort(sum(W{i}.^2,2),'descend');
end
end

function Z = shrink(V,r)
a = sqrt(sum(V.^2,2));
scale = zeros(size(a));
scale(a>r) = 1-r./a(a>r);
Z = V.*scale;
end
