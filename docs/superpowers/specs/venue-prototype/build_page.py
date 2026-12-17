import glob, json, os
t = open('template.html', encoding='utf-8').read()
data = {os.path.basename(p)[2:-5]: json.load(open(p)) for p in glob.glob('v_*.json')}
assert t.count('__OSM_DATA__') == 1
out = r'D:/Projects/IPL 2026/.superpowers/brainstorm/1166-1797451073/content/grounds-14-v2.html'
open(out, 'w', encoding='utf-8').write(t.replace('__OSM_DATA__', json.dumps(data, separators=(',', ':'))))
print(len(data), 'venues', sorted(data), os.path.getsize(out) // 1024, 'KB')
