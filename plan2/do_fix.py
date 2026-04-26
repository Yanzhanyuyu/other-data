import ast

with open('main.py', 'rb') as f:
    lines = f.readlines()

# Lines that need +4 spaces indentation (197-216)
target_lines = list(range(197, 217))  # 197 to 216 inclusive

new_lines = []
for i, line in enumerate(lines):
    line_num = i + 1
    if line_num in target_lines and not line.startswith(b'#') and line.strip():
        # Add 4 spaces at the beginning
        new_lines.append(b'    ' + line)
        print(f'Line {line_num}: +4 spaces')
    else:
        new_lines.append(line)

# Backup
with open('main.py.bak', 'wb') as f:
    f.writelines(lines)

# Write
with open('main.py', 'wb') as f:
    f.writelines(new_lines)

# Verify
try:
    with open('main.py', 'r', encoding='utf-8') as f:
        ast.parse(f.read())
    print('\nSyntax OK!')
except SyntaxError as e:
    print(f'\nSyntax error: {e}')
    with open('main.py.bak', 'rb') as f:
        with open('main.py', 'wb') as g:
            g.write(f.read())
    print('Restored backup')