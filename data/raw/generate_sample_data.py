import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from faker import Faker

fake = Faker()
random.seed(42)
np.random.seed(42)

def generate_customers(n=1000):
    """Generate sample customer data"""
    customers = []
    for i in range(1, n+1):
        customers.append({
            'customer_id': i,
            'email': fake.email(),
            'first_name': fake.first_name(),
            'last_name': fake.last_name(),
            'registration_date': fake.date_between(start_date='-4y', end_date='today'),
            'age': random.randint(18, 85) if random.random() > 0.05 else None,
            'city': fake.city() if random.random() > 0.02 else None,
            'country': fake.country() if random.random() > 0.01 else None
        })
    return pd.DataFrame(customers)

def generate_products(n=100):
    """Generate sample product data"""
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books', 
                 'Beauty', 'Toys', 'Automotive', 'Health', 'Food']
    
    subcategories = {
        'Electronics': ['Smartphones', 'Laptops', 'Headphones', 'Cameras', 'Tablets'],
        'Clothing': ['Shirts', 'Pants', 'Dresses', 'Shoes', 'Accessories'],
        'Home & Garden': ['Furniture', 'Decor', 'Kitchen', 'Bedding', 'Tools'],
        'Sports': ['Fitness', 'Outdoor', 'Team Sports', 'Water Sports', 'Winter Sports'],
        'Books': ['Fiction', 'Non-Fiction', 'Educational', 'Children', 'Comics']
    }
    
    products = []
    for i in range(1, n+1):
        category = random.choice(categories)
        subcategory = random.choice(subcategories.get(category, ['General']))
        cost = round(random.uniform(2.50, 750.00), 2)
        price = round(cost * random.uniform(1.2, 3.0), 2)
        
        products.append({
            'product_id': i,
            'product_name': fake.catch_phrase() + f" {subcategory}",
            'category': category,
            'subcategory': subcategory,
            'price': price,
            'cost': cost,
            'launch_date': fake.date_between(start_date='-6y', end_date='-1m'),
            'is_active': random.random() > 0.1
        })
    return pd.DataFrame(products)

def generate_orders(customers_df, n=5000):
    """Generate sample order data"""
    orders = []
    statuses = ['pending', 'processing', 'shipped', 'delivered', 'cancelled', 'returned']
    status_weights = [0.05, 0.10, 0.15, 0.60, 0.05, 0.05]
    payment_methods = ['credit_card', 'debit_card', 'paypal', 'bank_transfer']
    
    for i in range(1, n+1):
        customer_id = random.choice(customers_df['customer_id'].tolist())
        order_date = fake.date_time_between(start_date='-4y', end_date='now')
        
        orders.append({
            'order_id': i,
            'customer_id': customer_id,
            'order_date': order_date,
            'total_amount': round(random.uniform(10.00, 2500.00), 2),
            'status': random.choices(statuses, weights=status_weights)[0],
            'shipping_address': fake.address() if random.random() > 0.01 else None,
            'payment_method': random.choice(payment_methods)
        })
    return pd.DataFrame(orders)

def generate_order_items(orders_df, products_df, avg_items_per_order=2.5):
    """Generate sample order items data"""
    order_items = []
    item_id = 1
    
    for _, order in orders_df.iterrows():
        num_items = max(1, int(np.random.poisson(avg_items_per_order)))
        selected_products = random.sample(products_df['product_id'].tolist(), 
                                        min(num_items, len(products_df)))
        
        for product_id in selected_products:
            product = products_df[products_df['product_id'] == product_id].iloc[0]
            quantity = random.randint(1, 10)
            unit_price = product['price']
            discount = round(random.uniform(0, 200), 2) if random.random() > 0.6 else 0
            
            order_items.append({
                'order_item_id': item_id,
                'order_id': order['order_id'],
                'product_id': product_id,
                'quantity': quantity,
                'unit_price': unit_price,
                'discount_amount': discount
            })
            item_id += 1
    
    return pd.DataFrame(order_items)

def generate_marketing_campaigns(n=50):
    """Generate sample marketing campaign data"""
    channels = ['email', 'social_media', 'search_ads', 'display_ads', 'tv', 'radio', 'print', 'direct_mail']
    audiences = ['young_adults', 'families', 'seniors', 'professionals', 'students', 
                'luxury_buyers', 'budget_conscious', 'tech_enthusiasts', 'fitness_enthusiasts',
                'home_owners', 'parents', 'travelers']
    
    campaigns = []
    for i in range(1, n+1):
        start_date = fake.date_between(start_date='-4y', end_date='-1m')
        end_date = fake.date_between(start_date=start_date, end_date='today') if random.random() > 0.05 else None
        
        campaigns.append({
            'campaign_id': i,
            'campaign_name': f"{fake.catch_phrase()} Campaign {i}",
            'channel': random.choice(channels),
            'start_date': start_date,
            'end_date': end_date,
            'budget': round(random.uniform(1000, 100000), 2),
            'target_audience': random.choice(audiences),
            'conversion_rate': round(random.uniform(0.5, 15.2), 2) if random.random() > 0.1 else None
        })
    
    return pd.DataFrame(campaigns)

def main():
    """Generate all sample data and save to CSV files"""
    print("Generating sample data...")
    
    # Generate data
    customers_df = generate_customers(1000)
    products_df = generate_products(100)
    orders_df = generate_orders(customers_df, 5000)
    order_items_df = generate_order_items(orders_df, products_df)
    campaigns_df = generate_marketing_campaigns(50)
    
    # Save to CSV files
    customers_df.to_csv('data/raw/customers.csv', index=False)
    products_df.to_csv('data/raw/products.csv', index=False)
    orders_df.to_csv('data/raw/orders.csv', index=False)
    order_items_df.to_csv('data/raw/order_items.csv', index=False)
    campaigns_df.to_csv('data/raw/marketing_campaigns.csv', index=False)
    
    print(f"Generated data:")
    print(f"  - {len(customers_df)} customers")
    print(f"  - {len(products_df)} products") 
    print(f"  - {len(orders_df)} orders")
    print(f"  - {len(order_items_df)} order items")
    print(f"  - {len(campaigns_df)} marketing campaigns")
    
    # Generate summary statistics
    stats = {
        'customers': {
            'total_count': len(customers_df),
            'avg_age': customers_df['age'].mean(),
            'countries': customers_df['country'].nunique()
        },
        'products': {
            'total_count': len(products_df),
            'categories': products_df['category'].nunique(),
            'avg_price': products_df['price'].mean(),
            'active_products': products_df['is_active'].sum()
        },
        'orders': {
            'total_count': len(orders_df),
            'avg_order_value': orders_df['total_amount'].mean(),
            'unique_customers': orders_df['customer_id'].nunique()
        }
    }
    
    with open('data/raw/data_statistics.json', 'w') as f:
        json.dump(stats, f, indent=2, default=str)
    
    print("Sample data generation complete!")

if __name__ == "__main__":
    main()






