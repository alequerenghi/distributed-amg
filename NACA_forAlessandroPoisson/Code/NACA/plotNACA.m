x = linspace(0, 1, 1000) .^ 2 ;
[y, dy, ddy] = yNACA(x) ;
plot(x, y, '-b') ;
hold on ;

x = linspace(0, 1, 100) .^ 1.5 ;
[y, dy, ddy] = yNACA(x) ;
plot(x, y, '.b') ;
axis equal ;

xMid = ( x(1) + x(2) ) / 2 ;
yMid = ( y(1) + y(2) ) / 2 ;
plot(xMid, yMid, 'or') ;