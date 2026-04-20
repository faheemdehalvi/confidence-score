#!/usr/bin/env python3
"""Fix escaped quotes in backend/main.py"""

with open('backend/main.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace all escaped triple quotes with regular ones
content = content.replace('\\"\\"\\"', '"""')

with open('backend/main.py', 'w', encoding='utf-8') as f:
    f.write(content)
    
print('✓ Fixed escaped quotes')
