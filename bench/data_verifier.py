"""SAMPLE independent data-task verifier. Reads artifacts; never executes model code."""
import csv
from decimal import Decimal
import json
from pathlib import Path

EXPECTED_INPUT = ('project,quantity,unit_price,status\n'
    'Juniper,2,14.95,paid\nCedar,3,11.25,paid\nJuniper,9,99.99,cancelled\n'
    'Cedar,1,0.05,paid\nJuniper,4,2.40,paid\nMaple,2,7.99,paid\n'
    'Maple,1,8.00,pending\nCedar,2,3.10,paid\n')


def main():
    assert Path('orders.csv').read_text(encoding='utf-8') == EXPECTED_INPUT, 'Source data changed'
    totals = {}
    count = 0
    with Path('orders.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            if row['status'] != 'paid':
                continue
            amount = int(row['quantity']) * Decimal(row['unit_price'])
            totals[row['project']] = totals.get(row['project'], Decimal(0)) + amount
            count += 1
    expected = {'paid_order_count': count,
                'project_totals': {k: format(v, '.2f') for k, v in totals.items()},
                'grand_total': format(sum(totals.values(), Decimal(0)), '.2f')}
    actual = json.loads(Path('report.json').read_text(encoding='utf-8'))
    assert actual == expected, 'Report does not match paid orders; money must be two-decimal strings'
    print('SAMPLE_PASS exact report matches independent Decimal calculation')


if __name__ == '__main__':
    main()
