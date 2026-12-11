function status=XuAddRaw(name,data,format)
% Preserve case-sensitive Linux directory names; append native float32 RAW.
if nargin<3,format='float32';end
name=char(name);
if ~endsWith(lower(name),'.raw'),name=[name '.raw'];end
[fid,msg]=fopen(name,'a','ieee-le');assert(fid>=0,'Cannot append %s: %s',name,msg);
cleanup=onCleanup(@() fclose(fid));
count=fwrite(fid,data,format);assert(count==numel(data));status=1;
end
