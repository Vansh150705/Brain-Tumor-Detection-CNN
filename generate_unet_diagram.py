import graphviz
import os

def create_unet_diagram():
    # Initialize diagram
    dot = graphviz.Digraph(comment='U-Net Architecture', format='png')
    dot.attr(rankdir='TB', nodesep='0.8', ranksep='0.6')
    dot.attr('node', shape='box', style='filled', fontname='Arial', fontsize='12', width='1.5')
    
    # 1. Add Nodes
    dot.node('Input', 'Input Image', fillcolor='#E8E8E8') 
    
    # Encoder blocks (blue)
    for i in range(1, 5):
        dot.node(f'Enc{i}', f'Encoder Block {i}', fillcolor='lightblue')
        
    # Bottleneck (orange)
    dot.node('Bottleneck', 'Bottleneck', fillcolor='orange')
    
    # Decoder blocks (green)
    for i in range(4, 0, -1):
        dot.node(f'Dec{i}', f'Decoder Block {i}', fillcolor='lightgreen')
        
    # Output (red)
    dot.node('Output', 'Output', fillcolor='#FF8888') 
    
    # 2. Add structural alignment (U-shape)
    with dot.subgraph() as s:
        s.attr(rank='same')
        s.node('Input')
        s.node('Output')
        
    for i in range(1, 5):
        with dot.subgraph() as s:
            s.attr(rank='same')
            s.node(f'Enc{i}')
            s.node(f'Dec{i}')
            
    # 3. Add Edges
    # Down (Encoder path)
    dot.edge('Input', 'Enc1')
    for i in range(1, 4):
        dot.edge(f'Enc{i}', f'Enc{i+1}')
    dot.edge('Enc4', 'Bottleneck')
    
    # Up (Decoder path)
    dot.edge('Bottleneck', 'Dec4')
    for i in range(4, 1, -1):
        dot.edge(f'Dec{i}', f'Dec{i-1}')
    dot.edge('Dec1', 'Output')
    
    # Skip connections
    for i in range(1, 5):
        dot.edge(f'Enc{i}', f'Dec{i}', label=' Skip', style='dashed', fontcolor='#444444', color='#666666', fontname='Arial', fontsize='10')
        
    # Invisible edge to force Input on the left of Output
    dot.edge('Input', 'Output', style='invis')
    
    # 4. Save Diagram
    os.makedirs('plots', exist_ok=True)
    output_path = 'plots/unet_architecture_clean'
    try:
        dot_path = output_path + '.dot'
        dot.save(dot_path)
        print(f"Successfully saved dot source to {dot_path}")
        # Run dot via system command since PATH was missing in Python
        os.system(f'dot -Tpng "{dot_path}" -o "{output_path}.png"')
        print(f"Successfully saved diagram to {output_path}.png")
    except Exception as e:
        print(f"Error saving diagram: {e}")

if __name__ == '__main__':
    create_unet_diagram()
