function status=XuFpjFromTaichi(js_file,version)
assert(strcmp(version,'v3'),'This isolated experiment uses FPJ v3 only.');
runner='/home/zhujingping/AICT-code/runs/NeckExtension36/code/fpj_runner.py';
cmd=sprintf('"/home/zhujingping/env/tengmeng/bin/python" "%s" "%s"',runner,js_file);
status=system(cmd);
assert(status==0,'NeckExtension36 FPJ failed with exit %d',status);
end
