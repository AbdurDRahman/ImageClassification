import matplotlib.pyplot as plt


def plot_box_plots(data, attributes):
    for attr in attributes:
        stats_list = []

        for category, values in data.items():
            if attr in values:
                v = values[attr]
                # Map your tuple to the format bxp expects
                stats = {
                    'label': category,
                    'whislo': v[0],  # Min
                    'q1': v[1],  # Q1
                    'med': v[2],  # Median
                    'q3': v[3],  # Q3
                    'whishi': v[4]  # Max
                }
                stats_list.append(stats)

        # 3. Plotting correctly
        fig, ax = plt.subplots(figsize=(15, 6))

        # Call bxp on 'ax', not 'plt'
        ax.bxp(stats_list, showfliers=False)

        ax.set_title(f'Comparison of {attr.capitalize()} across Classes', fontsize=14)
        ax.set_ylabel('Value')
        plt.xticks(rotation=45)
        ax.grid(axis='y', linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.show()