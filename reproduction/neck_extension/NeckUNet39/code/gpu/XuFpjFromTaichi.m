function status=XuFpjFromTaichi(js_file,version)
assert(strcmp(version,'v3'),'This isolated experiment uses FPJ v3 only.');
runner='/home/zhujingping/AICT-code/runs/NeckUNet39/code/fpj_runner.py';
cmd=sprintf('"/home/zhujingping/env/tengmeng/bin/python" "%s" "%s"',runner,js_file);
status=system(cmd);
assert(status==0,'NeckUNet39 FPJ failed with exit %d',status);
end
