function [x, y] = getMinimumDistance(xP, yP)
  x = xP ;
  if x < 1e-6
    x = 1e-6;
  end
  for i = 1 : 10
    [y, dy, ddy] = yNACA(x) ;
    plot(x, y, 'or') ;
    %pause(1) ;
    h = x + (y - yP)*dy ;
    dh = 1 + dy^2 + (y-yP)*ddy ;
    x = x + (xP - h) / dh ;
    if x < 0
      x = 1e-6 ;
    end
  end
end