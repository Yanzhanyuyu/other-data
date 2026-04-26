#!/usr/bin/env python3
"""修复 main.py 的缩进问题"""

with open('main.py', 'rb') as f:
    lines = f.readlines()

# Fix indentation for lines around except/finally block
# Based on byte inspection:
# Line 197: except should be 4 spaces (currently 0)
# Line 198: print inside except should be 8 spaces (currently 4)
# Line 199: finally should be 4 spaces (currently 0)
# Line 200: cap.release() should be 8 spaces (currently 4)
# Line 201: if writer should be 8 spaces (currently 4)
# Line 202: writer.release() should be 12 spaces (currently 8) - OK already
# Line 204: summary = should be 8 spaces (currently 4)
# Lines 205-216: print/return should be 8 spaces (currently 4)

new_lines = []
for i, line in enumerate(lines):
    line_num = i + 1
    stripped = line.lstrip()
    current_spaces = len(line) - len(stripped)

    # Lines that need fixing
    if line_num == 197 and current_spaces == 0:
        new_lines.append(b'    except KeyboardInterrupt:\n')
        print(f"Line 197: fixed except indentation")
    elif line_num == 198 and current_spaces == 4:
        new_lines.append(b'        print("\\n\\xe7\\x94\\xa8\\xe6\\x88\\xb7\\xe4\\xb8\\xad\\xe6\\x96\\xad")\n')
        print(f"Line 198: fixed print indentation")
    elif line_num == 199 and current_spaces == 0:
        new_lines.append(b'    finally:\n')
        print(f"Line 199: fixed finally indentation")
    elif line_num == 200 and current_spaces == 4:
        new_lines.append(b'        cap.release()\n')
        print(f"Line 200: fixed cap.release indentation")
    elif line_num == 201 and current_spaces == 4:
        new_lines.append(b'        if writer:\n')
        print(f"Line 201: fixed if writer indentation")
    elif line_num == 202 and current_spaces == 8:
        new_lines.append(b'            writer.release()\n')
        print(f"Line 202: fixed writer.release indentation")
    elif line_num == 204 and current_spaces == 4:
        new_lines.append(b'        summary = metrics.get_summary()\n')
        print(f"Line 204: fixed summary indentation")
    elif line_num == 205 and current_spaces == 4:
        new_lines.append(b'        print(f"\\n{\'=\'*60}")\n')
        print(f"Line 205: fixed print indentation")
    elif line_num == 206 and current_spaces == 4:
        new_lines.append(b'        print("\\xe6\\x80\\xa7\\xe8\\x83\\xbd\\xe7\\xbb\\x9f\\xe8\\xae\\xa1\\xe6\\x91\\x98\\xe8\\xa6\\x81")\n')
        print(f"Line 206: fixed print indentation")
    elif line_num == 207 and current_spaces == 4:
        new_lines.append(b'        print(f"{\'=\'*60}")\n')
        print(f"Line 207: fixed print indentation")
    elif line_num == 208 and current_spaces == 4:
        new_lines.append(b'        print(f"\\xe6\\x80\\xbb\\xe5\\xb8\\xa7\\xe6\\x95\\xb0: {summary[\'total_frames\']}")\n')
        print(f"Line 208: fixed print indentation")
    elif line_num == 209 and current_spaces == 4:
        new_lines.append(b'        print(f"\\xe5\\xb9\\xb3\\xe5\\x9d\\x87 FPS: {summary[\'avg_fps\']:.2f}")\n')
        print(f"Line 209: fixed print indentation")
    elif line_num == 210 and current_spaces == 4:
        new_lines.append(b'        print(f"\\xe5\\xb9\\xb3\\xe5\\x9d\\x87\\xe6\\xa3\\x80\\xe6\\xb5\\x8b\\xe8\\x80\\x97\\xe6\\x97\\xb6: {summary[\'avg_detection_time_ms\']:.2f} ms")\n')
        print(f"Line 210: fixed print indentation")
    elif line_num == 211 and current_spaces == 4:
        new_lines.append(b'        print(f"\\xe5\\xb9\\xb3\\xe5\\x9d\\x87\\xe8\\xb7\\x9f\\xe8\\xb8\\xaa\\xe8\\x80\\x97\\xe6\\x97\\xb6: {summary[\'avg_tracking_time_ms\']:.2f} ms")\n')
        print(f"Line 211: fixed print indentation")
    elif line_num == 212 and current_spaces == 4:
        new_lines.append(b'        print(f"\\xe5\\x94\\xaf\\xe4\\xb8\\x80\\xe8\\xbd\\xa8\\xe8\\xbf\\xb9\\xe6\\x95\\xb0: {summary[\'total_unique_tracks\']}")\n')
        print(f"Line 212: fixed print indentation")
    elif line_num == 213 and current_spaces == 4:
        new_lines.append(b'        print(f"\\xe6\\x9c\\x80\\xe9\\x95\\xbf\\xe8\\xb7\\x9f\\xe8\\xb8\\xaa\\xe6\\x8c\\x81\\xe7\\xbb\\xad: {summary[\'max_track_duration\']} \\xe5\\xb8\\xa7")\n')
        print(f"Line 213: fixed print indentation")
    elif line_num == 214 and current_spaces == 4:
        new_lines.append(b'        print(f"{\'=\'*60}\\n")\n')
        print(f"Line 214: fixed print indentation")
    elif line_num == 216 and current_spaces == 4:
        new_lines.append(b'        return True, summary\n')
        print(f"Line 216: fixed return indentation")
    else:
        new_lines.append(line)

# Backup original
with open('main.py.bak', 'wb') as f:
    f.writelines(lines)

# Write fixed version
with open('main.py', 'wb') as f:
    f.writelines(new_lines)

print("\nFixed main.py written. Original backed up as main.py.bak")

# Verify syntax
try:
    with open('main.py', 'r', encoding='utf-8') as f:
        import ast
        ast.parse(f.read())
    print("Syntax check PASSED!")
except SyntaxError as e:
    print(f"Syntax check FAILED: {e}")
    # Restore backup
    with open('main.py.bak', 'rb') as f:
        with open('main.py', 'wb') as g:
            g.write(f.read())
    print("Restored from backup")