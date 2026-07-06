xV = linspace(0, 1, 1000) .^ 2 ;
[yV, z, zz] = yNACA(xV) ;

hold on ;
%plot(xV, yV, '.b') ;
plot(xV, yV, '-b') ;
axis equal ;

xP = 0.00001 ;
yP = 0.004 ;
plot(xP, yP, '.r') ;
[xM, yM] = getMinimumDistance(xP, yP) ;

plot([xP, xM], [yP, yM], '-k') ;

