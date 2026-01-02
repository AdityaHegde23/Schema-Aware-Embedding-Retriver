"""
Database Schema Definition for Schema-Aware Embedding Retriever
================================================================

This module defines a 5-table database schema with comprehensive metadata
for testing schema-aware embedding and retrieval capabilities.

Tables:
1. customers - Customer demographic and profile information
2. products - Product catalog with categories and attributes  
3. orders - Order transactions linking customers and products
4. marketing_campaigns - Marketing campaign data and performance
5. sales_metrics - Aggregated sales performance metrics

Each table includes:
- Column definitions with types and constraints
- Descriptive metadata for embedding generation
- Statistical information for numeric encoding
- Relationship mappings for graph embeddings
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union
from enum import Enum
import json

class DataType(Enum):
    INTEGER = "integer"
    FLOAT = "float" 
    STRING = "string"
    BOOLEAN = "boolean"
    DATE = "date"
    DATETIME = "datetime"
    DECIMAL = "decimal"

class RelationshipType(Enum):
    ONE_TO_ONE = "one_to_one"
    ONE_TO_MANY = "one_to_many"
    MANY_TO_MANY = "many_to_many"

@dataclass
class ColumnMetadata:
    """Comprehensive metadata for a database column"""
    name: str
    data_type: DataType
    description: str
    is_nullable: bool = True
    is_primary_key: bool = False
    is_foreign_key: bool = False
    foreign_key_table: Optional[str] = None
    foreign_key_column: Optional[str] = None
    
    # Statistical metadata for embedding
    cardinality: Optional[int] = None  # Number of unique values
    min_value: Optional[Union[int, float]] = None
    max_value: Optional[Union[int, float]] = None
    avg_value: Optional[float] = None
    std_dev: Optional[float] = None
    null_percentage: float = 0.0
    
    # Semantic metadata
    semantic_tags: List[str] = field(default_factory=list)
    business_meaning: str = ""
    example_values: List[str] = field(default_factory=list)
    
    # Usage patterns
    commonly_filtered: bool = False
    commonly_grouped: bool = False
    commonly_aggregated: bool = False

@dataclass
class TableMetadata:
    """Comprehensive metadata for a database table"""
    name: str
    description: str
    columns: List[ColumnMetadata]
    primary_key: List[str]
    
    # Business context
    business_domain: str = ""
    update_frequency: str = ""  # daily, hourly, real-time, etc.
    data_source: str = ""
    
    # Usage patterns
    common_joins: List[str] = field(default_factory=list)
    common_filters: List[str] = field(default_factory=list)
    row_count_estimate: int = 0

@dataclass 
class Relationship:
    """Defines relationships between tables"""
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    relationship_type: RelationshipType
    description: str

@dataclass
class MetricDefinition:
    """Business metric definitions for retrieval"""
    name: str
    description: str
    calculation: str
    tables_used: List[str]
    columns_used: List[str]
    business_question: str
    metric_type: str  # count, sum, avg, ratio, etc.
    
class DatabaseSchema:
    """Complete database schema with metadata"""
    
    def __init__(self):
        self.tables = self._define_tables()
        self.relationships = self._define_relationships()
        self.metrics = self._define_metrics()
    
    def _define_tables(self) -> Dict[str, TableMetadata]:
        """Define all tables with comprehensive metadata"""
        
        # CUSTOMERS TABLE
        customers = TableMetadata(
            name="customers",
            description="Customer demographic and profile information including registration details and segmentation data",
            business_domain="Customer Management",
            update_frequency="daily",
            data_source="CRM System",
            row_count_estimate=50000,
            common_joins=["orders", "marketing_campaigns"],
            common_filters=["customer_segment", "registration_date", "country"],
            primary_key=["customer_id"],
            columns=[
                ColumnMetadata(
                    name="customer_id",
                    data_type=DataType.INTEGER,
                    description="Unique identifier for each customer",
                    is_nullable=False,
                    is_primary_key=True,
                    cardinality=50000,
                    business_meaning="Primary key for customer identification",
                    semantic_tags=["identifier", "primary_key"],
                    commonly_filtered=True
                ),
                ColumnMetadata(
                    name="first_name", 
                    data_type=DataType.STRING,
                    description="Customer's first name",
                    cardinality=15000,
                    business_meaning="Personal identification for customer communication",
                    semantic_tags=["personal_info", "name"],
                    example_values=["John", "Sarah", "Michael", "Emma"]
                ),
                ColumnMetadata(
                    name="last_name",
                    data_type=DataType.STRING, 
                    description="Customer's last name or surname",
                    cardinality=25000,
                    business_meaning="Family name for customer identification",
                    semantic_tags=["personal_info", "name"],
                    example_values=["Smith", "Johnson", "Williams", "Brown"]
                ),
                ColumnMetadata(
                    name="email",
                    data_type=DataType.STRING,
                    description="Customer's email address for communication",
                    cardinality=50000,
                    business_meaning="Primary contact method for digital communication",
                    semantic_tags=["contact_info", "email", "unique"],
                    commonly_filtered=True
                ),
                ColumnMetadata(
                    name="registration_date",
                    data_type=DataType.DATE,
                    description="Date when customer first registered with the platform",
                    business_meaning="Customer acquisition timing for cohort analysis",
                    semantic_tags=["temporal", "acquisition"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="country",
                    data_type=DataType.STRING,
                    description="Customer's country of residence",
                    cardinality=45,
                    business_meaning="Geographic segmentation for regional analysis",
                    semantic_tags=["geographic", "location"],
                    example_values=["USA", "Canada", "UK", "Germany", "France"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="age",
                    data_type=DataType.INTEGER,
                    description="Customer's age in years",
                    min_value=18,
                    max_value=85,
                    avg_value=42.5,
                    std_dev=15.2,
                    business_meaning="Demographic segmentation for age-based targeting",
                    semantic_tags=["demographic", "age"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="customer_segment",
                    data_type=DataType.STRING,
                    description="Business-defined customer segment based on behavior and value",
                    cardinality=5,
                    business_meaning="Strategic customer classification for targeted marketing",
                    semantic_tags=["segmentation", "business_category"],
                    example_values=["Premium", "Standard", "Budget", "Enterprise", "New"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="lifetime_value",
                    data_type=DataType.DECIMAL,
                    description="Total monetary value of customer's purchases to date",
                    min_value=0.0,
                    max_value=50000.0,
                    avg_value=1250.0,
                    std_dev=2100.0,
                    business_meaning="Customer value metric for prioritization and retention",
                    semantic_tags=["financial", "kpi", "value"],
                    commonly_filtered=True,
                    commonly_aggregated=True
                )
            ]
        )
        
        # PRODUCTS TABLE  
        products = TableMetadata(
            name="products",
            description="Product catalog containing item details, categories, pricing, and inventory information",
            business_domain="Product Management", 
            update_frequency="hourly",
            data_source="Product Management System",
            row_count_estimate=5000,
            common_joins=["orders", "sales_metrics"],
            common_filters=["category", "price_range", "brand"],
            primary_key=["product_id"],
            columns=[
                ColumnMetadata(
                    name="product_id",
                    data_type=DataType.INTEGER,
                    description="Unique identifier for each product in the catalog",
                    is_nullable=False,
                    is_primary_key=True,
                    cardinality=5000,
                    business_meaning="Primary key for product identification and inventory tracking",
                    semantic_tags=["identifier", "primary_key"],
                    commonly_filtered=True
                ),
                ColumnMetadata(
                    name="product_name",
                    data_type=DataType.STRING,
                    description="Human-readable name of the product",
                    cardinality=4800,
                    business_meaning="Product identification for customer-facing displays",
                    semantic_tags=["product_info", "display_name"],
                    example_values=["Wireless Headphones", "Laptop Stand", "Coffee Maker", "Running Shoes"]
                ),
                ColumnMetadata(
                    name="category",
                    data_type=DataType.STRING,
                    description="Product category classification for organization and filtering",
                    cardinality=25,
                    business_meaning="Product taxonomy for navigation and analysis",
                    semantic_tags=["classification", "taxonomy"],
                    example_values=["Electronics", "Home & Garden", "Clothing", "Sports", "Books"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="subcategory", 
                    data_type=DataType.STRING,
                    description="More specific product classification within category",
                    cardinality=120,
                    business_meaning="Detailed product classification for targeted analysis",
                    semantic_tags=["classification", "taxonomy", "detailed"],
                    example_values=["Audio Equipment", "Office Accessories", "Kitchen Appliances"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="brand",
                    data_type=DataType.STRING,
                    description="Product brand or manufacturer name",
                    cardinality=200,
                    business_meaning="Brand analysis and vendor relationship management",
                    semantic_tags=["brand", "manufacturer"],
                    example_values=["Apple", "Samsung", "Nike", "Sony", "Generic"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="price",
                    data_type=DataType.DECIMAL,
                    description="Current selling price of the product in USD",
                    min_value=5.99,
                    max_value=2999.99,
                    avg_value=89.50,
                    std_dev=145.20,
                    business_meaning="Revenue generation and pricing strategy analysis",
                    semantic_tags=["financial", "pricing"],
                    commonly_filtered=True,
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="cost",
                    data_type=DataType.DECIMAL,
                    description="Product cost basis for margin calculation",
                    min_value=2.50,
                    max_value=1800.00,
                    avg_value=45.25,
                    std_dev=85.60,
                    business_meaning="Profitability analysis and margin optimization",
                    semantic_tags=["financial", "cost", "internal"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="stock_quantity",
                    data_type=DataType.INTEGER,
                    description="Current inventory level for the product",
                    min_value=0,
                    max_value=10000,
                    avg_value=150,
                    std_dev=200,
                    business_meaning="Inventory management and availability tracking",
                    semantic_tags=["inventory", "operations"],
                    commonly_filtered=True
                ),
                ColumnMetadata(
                    name="launch_date",
                    data_type=DataType.DATE,
                    description="Date when product was first made available for sale",
                    business_meaning="Product lifecycle analysis and performance tracking",
                    semantic_tags=["temporal", "product_lifecycle"],
                    commonly_filtered=True,
                    commonly_grouped=True
                )
            ]
        )
        
        # ORDERS TABLE
        orders = TableMetadata(
            name="orders", 
            description="Transaction records capturing customer purchases with order details and fulfillment status",
            business_domain="Sales & Transactions",
            update_frequency="real-time",
            data_source="E-commerce Platform",
            row_count_estimate=200000,
            common_joins=["customers", "products"],
            common_filters=["order_date", "order_status", "customer_id"],
            primary_key=["order_id"],
            columns=[
                ColumnMetadata(
                    name="order_id",
                    data_type=DataType.INTEGER,
                    description="Unique identifier for each customer order",
                    is_nullable=False,
                    is_primary_key=True,
                    cardinality=200000,
                    business_meaning="Primary key for order tracking and fulfillment",
                    semantic_tags=["identifier", "primary_key"],
                    commonly_filtered=True
                ),
                ColumnMetadata(
                    name="customer_id",
                    data_type=DataType.INTEGER,
                    description="Reference to the customer who placed the order",
                    is_foreign_key=True,
                    foreign_key_table="customers",
                    foreign_key_column="customer_id",
                    cardinality=45000,
                    business_meaning="Customer relationship for order attribution and analysis",
                    semantic_tags=["foreign_key", "relationship"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="product_id", 
                    data_type=DataType.INTEGER,
                    description="Reference to the product purchased in this order",
                    is_foreign_key=True,
                    foreign_key_table="products", 
                    foreign_key_column="product_id",
                    cardinality=4500,
                    business_meaning="Product relationship for sales analysis and inventory tracking",
                    semantic_tags=["foreign_key", "relationship"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="order_date",
                    data_type=DataType.DATETIME,
                    description="Timestamp when the order was placed by the customer",
                    business_meaning="Temporal analysis for sales trends and seasonality",
                    semantic_tags=["temporal", "transaction_time"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="quantity",
                    data_type=DataType.INTEGER,
                    description="Number of units of the product ordered",
                    min_value=1,
                    max_value=50,
                    avg_value=2.1,
                    std_dev=1.8,
                    business_meaning="Volume analysis for demand planning and inventory",
                    semantic_tags=["quantity", "volume"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="unit_price",
                    data_type=DataType.DECIMAL,
                    description="Price per unit at the time of purchase",
                    min_value=5.99,
                    max_value=2999.99,
                    avg_value=89.50,
                    std_dev=145.20,
                    business_meaning="Historical pricing for revenue analysis and price elasticity",
                    semantic_tags=["financial", "pricing", "historical"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="total_amount",
                    data_type=DataType.DECIMAL,
                    description="Total monetary value of the order line (quantity * unit_price)",
                    min_value=5.99,
                    max_value=14999.95,
                    avg_value=187.95,
                    std_dev=425.60,
                    business_meaning="Revenue measurement and financial reporting",
                    semantic_tags=["financial", "revenue", "calculated"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="order_status",
                    data_type=DataType.STRING,
                    description="Current fulfillment status of the order",
                    cardinality=6,
                    business_meaning="Operational tracking for fulfillment and customer service",
                    semantic_tags=["status", "operations"],
                    example_values=["Pending", "Processing", "Shipped", "Delivered", "Cancelled", "Returned"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="shipping_cost",
                    data_type=DataType.DECIMAL,
                    description="Cost of shipping charged to customer",
                    min_value=0.0,
                    max_value=99.99,
                    avg_value=8.50,
                    std_dev=12.30,
                    null_percentage=15.0,
                    business_meaning="Shipping revenue and logistics cost analysis",
                    semantic_tags=["financial", "shipping", "logistics"],
                    commonly_aggregated=True
                )
            ]
        )
        
        # MARKETING_CAMPAIGNS TABLE
        marketing_campaigns = TableMetadata(
            name="marketing_campaigns",
            description="Marketing campaign data including performance metrics and customer engagement tracking",
            business_domain="Marketing & Advertising",
            update_frequency="daily",
            data_source="Marketing Automation Platform", 
            row_count_estimate=500,
            common_joins=["customers"],
            common_filters=["campaign_type", "start_date", "status"],
            primary_key=["campaign_id"],
            columns=[
                ColumnMetadata(
                    name="campaign_id",
                    data_type=DataType.INTEGER,
                    description="Unique identifier for each marketing campaign",
                    is_nullable=False,
                    is_primary_key=True,
                    cardinality=500,
                    business_meaning="Primary key for campaign tracking and performance analysis",
                    semantic_tags=["identifier", "primary_key"],
                    commonly_filtered=True
                ),
                ColumnMetadata(
                    name="campaign_name",
                    data_type=DataType.STRING,
                    description="Human-readable name of the marketing campaign",
                    cardinality=480,
                    business_meaning="Campaign identification for reporting and analysis",
                    semantic_tags=["campaign_info", "display_name"],
                    example_values=["Summer Sale 2024", "New Customer Welcome", "Holiday Promotion"]
                ),
                ColumnMetadata(
                    name="campaign_type",
                    data_type=DataType.STRING,
                    description="Type or category of marketing campaign",
                    cardinality=8,
                    business_meaning="Campaign classification for strategy analysis",
                    semantic_tags=["classification", "marketing_type"],
                    example_values=["Email", "Social Media", "PPC", "Display", "Influencer", "SEO"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="start_date",
                    data_type=DataType.DATE,
                    description="Date when the campaign was launched",
                    business_meaning="Campaign timeline for performance tracking",
                    semantic_tags=["temporal", "campaign_lifecycle"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="end_date",
                    data_type=DataType.DATE,
                    description="Date when the campaign concluded or is scheduled to end",
                    null_percentage=20.0,
                    business_meaning="Campaign duration analysis and planning",
                    semantic_tags=["temporal", "campaign_lifecycle"],
                    commonly_filtered=True
                ),
                ColumnMetadata(
                    name="budget",
                    data_type=DataType.DECIMAL,
                    description="Total budget allocated for the campaign",
                    min_value=500.0,
                    max_value=100000.0,
                    avg_value=15000.0,
                    std_dev=18500.0,
                    business_meaning="Investment tracking and ROI calculation",
                    semantic_tags=["financial", "budget", "investment"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="impressions",
                    data_type=DataType.INTEGER,
                    description="Number of times campaign content was displayed",
                    min_value=1000,
                    max_value=5000000,
                    avg_value=250000,
                    std_dev=450000,
                    business_meaning="Reach measurement for brand awareness analysis",
                    semantic_tags=["performance", "reach", "awareness"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="clicks",
                    data_type=DataType.INTEGER,
                    description="Number of clicks or interactions with campaign content",
                    min_value=50,
                    max_value=150000,
                    avg_value=8750,
                    std_dev=15200,
                    business_meaning="Engagement measurement for campaign effectiveness",
                    semantic_tags=["performance", "engagement", "interaction"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="conversions",
                    data_type=DataType.INTEGER,
                    description="Number of desired actions completed (purchases, signups, etc.)",
                    min_value=5,
                    max_value=5000,
                    avg_value=425,
                    std_dev=680,
                    business_meaning="Success measurement for ROI and effectiveness analysis",
                    semantic_tags=["performance", "conversion", "success"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="cost_per_click",
                    data_type=DataType.DECIMAL,
                    description="Average cost paid per click (budget/clicks)",
                    min_value=0.10,
                    max_value=15.00,
                    avg_value=1.75,
                    std_dev=2.20,
                    business_meaning="Efficiency metric for campaign cost optimization",
                    semantic_tags=["financial", "efficiency", "calculated"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="target_segment",
                    data_type=DataType.STRING,
                    description="Customer segment targeted by this campaign",
                    cardinality=5,
                    business_meaning="Targeting strategy for personalization analysis",
                    semantic_tags=["targeting", "segmentation"],
                    example_values=["Premium", "Standard", "Budget", "New Customers", "All"],
                    commonly_filtered=True,
                    commonly_grouped=True
                )
            ]
        )
        
        # SALES_METRICS TABLE
        sales_metrics = TableMetadata(
            name="sales_metrics",
            description="Aggregated sales performance metrics and KPIs for business intelligence and reporting",
            business_domain="Business Intelligence",
            update_frequency="daily",
            data_source="Data Warehouse ETL",
            row_count_estimate=10000,
            common_joins=["products"],
            common_filters=["metric_date", "product_category", "region"],
            primary_key=["metric_id"],
            columns=[
                ColumnMetadata(
                    name="metric_id",
                    data_type=DataType.INTEGER,
                    description="Unique identifier for each metrics record",
                    is_nullable=False,
                    is_primary_key=True,
                    cardinality=10000,
                    business_meaning="Primary key for metrics tracking and historical analysis",
                    semantic_tags=["identifier", "primary_key"],
                    commonly_filtered=True
                ),
                ColumnMetadata(
                    name="metric_date",
                    data_type=DataType.DATE,
                    description="Date for which the metrics are calculated",
                    business_meaning="Time dimension for trend analysis and reporting",
                    semantic_tags=["temporal", "reporting_period"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="product_category",
                    data_type=DataType.STRING,
                    description="Product category for which metrics are aggregated",
                    cardinality=25,
                    business_meaning="Category-level performance analysis",
                    semantic_tags=["classification", "aggregation_level"],
                    example_values=["Electronics", "Home & Garden", "Clothing", "Sports", "Books"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="region",
                    data_type=DataType.STRING,
                    description="Geographic region for metrics aggregation",
                    cardinality=8,
                    business_meaning="Regional performance comparison and analysis",
                    semantic_tags=["geographic", "aggregation_level"],
                    example_values=["North America", "Europe", "Asia Pacific", "Latin America"],
                    commonly_filtered=True,
                    commonly_grouped=True
                ),
                ColumnMetadata(
                    name="total_revenue",
                    data_type=DataType.DECIMAL,
                    description="Sum of all sales revenue for the period and segment",
                    min_value=0.0,
                    max_value=500000.0,
                    avg_value=25000.0,
                    std_dev=35000.0,
                    business_meaning="Primary revenue KPI for financial performance",
                    semantic_tags=["financial", "kpi", "revenue"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="total_orders",
                    data_type=DataType.INTEGER,
                    description="Count of orders placed for the period and segment",
                    min_value=0,
                    max_value=5000,
                    avg_value=280,
                    std_dev=420,
                    business_meaning="Volume KPI for demand and activity analysis",
                    semantic_tags=["volume", "kpi", "activity"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="unique_customers",
                    data_type=DataType.INTEGER,
                    description="Count of distinct customers who made purchases",
                    min_value=0,
                    max_value=2500,
                    avg_value=195,
                    std_dev=285,
                    business_meaning="Customer reach and engagement measurement",
                    semantic_tags=["customer", "kpi", "reach"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="average_order_value",
                    data_type=DataType.DECIMAL,
                    description="Average monetary value per order (total_revenue/total_orders)",
                    min_value=15.00,
                    max_value=850.00,
                    avg_value=89.25,
                    std_dev=95.40,
                    business_meaning="Customer spending behavior and pricing effectiveness",
                    semantic_tags=["financial", "kpi", "calculated", "behavior"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="repeat_purchase_rate",
                    data_type=DataType.DECIMAL,
                    description="Percentage of customers who made multiple purchases",
                    min_value=0.0,
                    max_value=1.0,
                    avg_value=0.35,
                    std_dev=0.15,
                    business_meaning="Customer loyalty and retention measurement",
                    semantic_tags=["customer", "kpi", "loyalty", "percentage"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="customer_acquisition_cost",
                    data_type=DataType.DECIMAL,
                    description="Average cost to acquire a new customer",
                    min_value=5.00,
                    max_value=200.00,
                    avg_value=45.50,
                    std_dev=35.20,
                    business_meaning="Marketing efficiency and profitability analysis",
                    semantic_tags=["financial", "kpi", "marketing", "efficiency"],
                    commonly_aggregated=True
                ),
                ColumnMetadata(
                    name="profit_margin",
                    data_type=DataType.DECIMAL,
                    description="Profit margin percentage for the period and segment",
                    min_value=0.05,
                    max_value=0.65,
                    avg_value=0.28,
                    std_dev=0.12,
                    business_meaning="Profitability measurement for business optimization",
                    semantic_tags=["financial", "kpi", "profitability", "percentage"],
                    commonly_aggregated=True
                )
            ]
        )
        
        return {
            "customers": customers,
            "products": products, 
            "orders": orders,
            "marketing_campaigns": marketing_campaigns,
            "sales_metrics": sales_metrics
        }
    
    def _define_relationships(self) -> List[Relationship]:
        """Define foreign key relationships between tables"""
        return [
            Relationship(
                from_table="orders",
                from_column="customer_id", 
                to_table="customers",
                to_column="customer_id",
                relationship_type=RelationshipType.MANY_TO_ONE,
                description="Each order belongs to one customer; customers can have multiple orders"
            ),
            Relationship(
                from_table="orders",
                from_column="product_id",
                to_table="products", 
                to_column="product_id",
                relationship_type=RelationshipType.MANY_TO_ONE,
                description="Each order line contains one product; products can be in multiple orders"
            ),
            Relationship(
                from_table="marketing_campaigns",
                from_column="target_segment",
                to_table="customers",
                to_column="customer_segment", 
                relationship_type=RelationshipType.ONE_TO_MANY,
                description="Marketing campaigns target customer segments; segments can have multiple campaigns"
            ),
            Relationship(
                from_table="sales_metrics",
                from_column="product_category",
                to_table="products",
                to_column="category",
                relationship_type=RelationshipType.ONE_TO_MANY, 
                description="Sales metrics aggregate by product category; categories have multiple products"
            )
        ]
    
    def _define_metrics(self) -> List[MetricDefinition]:
        """Define business metrics for retrieval testing"""
        return [
            MetricDefinition(
                name="Customer Lifetime Value",
                description="Total monetary value a customer brings over their entire relationship",
                calculation="SUM(orders.total_amount) GROUP BY customer_id",
                tables_used=["customers", "orders"],
                columns_used=["customer_id", "total_amount"],
                business_question="What is the total value of each customer?",
                metric_type="sum"
            ),
            MetricDefinition(
                name="Average Order Value",
                description="Average monetary value per order across all transactions",
                calculation="AVG(orders.total_amount)",
                tables_used=["orders"],
                columns_used=["total_amount"],
                business_question="What is the typical order size?",
                metric_type="average"
            ),
            MetricDefinition(
                name="Monthly Revenue Growth",
                description="Month-over-month percentage change in total revenue",
                calculation="(current_month_revenue - previous_month_revenue) / previous_month_revenue * 100",
                tables_used=["orders"],
                columns_used=["total_amount", "order_date"],
                business_question="How is our revenue growing month to month?",
                metric_type="percentage_change"
            ),
            MetricDefinition(
                name="Product Category Performance",
                description="Revenue and order volume by product category",
                calculation="SUM(orders.total_amount), COUNT(orders.order_id) GROUP BY products.category",
                tables_used=["orders", "products"],
                columns_used=["total_amount", "order_id", "category"],
                business_question="Which product categories are performing best?",
                metric_type="aggregation"
            ),
            MetricDefinition(
                name="Customer Acquisition Rate",
                description="Number of new customers acquired per time period",
                calculation="COUNT(DISTINCT customer_id) WHERE registration_date >= period_start",
                tables_used=["customers"],
                columns_used=["customer_id", "registration_date"],
                business_question="How many new customers are we acquiring?",
                metric_type="count"
            ),
            MetricDefinition(
                name="Repeat Purchase Rate",
                description="Percentage of customers who make more than one purchase",
                calculation="COUNT(customers with >1 order) / COUNT(total customers) * 100",
                tables_used=["customers", "orders"],
                columns_used=["customer_id"],
                business_question="What percentage of customers come back to buy again?",
                metric_type="percentage"
            ),
            MetricDefinition(
                name="Campaign ROI",
                description="Return on investment for marketing campaigns",
                calculation="(campaign_revenue - campaign_cost) / campaign_cost * 100",
                tables_used=["marketing_campaigns", "orders"],
                columns_used=["budget", "conversions", "total_amount"],
                business_question="Which marketing campaigns are most profitable?",
                metric_type="ratio"
            ),
            MetricDefinition(
                name="Inventory Turnover",
                description="Rate at which inventory is sold and replaced",
                calculation="SUM(orders.quantity) / AVG(products.stock_quantity)",
                tables_used=["orders", "products"],
                columns_used=["quantity", "stock_quantity"],
                business_question="How efficiently are we managing inventory?",
                metric_type="ratio"
            ),
            MetricDefinition(
                name="Customer Segmentation Distribution",
                description="Breakdown of customers by segment with revenue contribution",
                calculation="COUNT(customers), SUM(lifetime_value) GROUP BY customer_segment",
                tables_used=["customers"],
                columns_used=["customer_segment", "lifetime_value"],
                business_question="How are our customers distributed across segments?",
                metric_type="distribution"
            ),
            MetricDefinition(
                name="Geographic Revenue Analysis",
                description="Revenue performance by geographic region",
                calculation="SUM(orders.total_amount) GROUP BY customers.country",
                tables_used=["orders", "customers"],
                columns_used=["total_amount", "country"],
                business_question="Which geographic markets are most valuable?",
                metric_type="geographic_aggregation"
            )
        ]
    
    def get_table_metadata(self, table_name: str) -> Optional[TableMetadata]:
        """Get metadata for a specific table"""
        return self.tables.get(table_name)
    
    def get_column_metadata(self, table_name: str, column_name: str) -> Optional[ColumnMetadata]:
        """Get metadata for a specific column"""
        table = self.get_table_metadata(table_name)
        if table:
            for column in table.columns:
                if column.name == column_name:
                    return column
        return None
    
    def get_relationships_for_table(self, table_name: str) -> List[Relationship]:
        """Get all relationships involving a specific table"""
        return [rel for rel in self.relationships 
                if rel.from_table == table_name or rel.to_table == table_name]
    
    def get_metrics_using_table(self, table_name: str) -> List[MetricDefinition]:
        """Get all metrics that use a specific table"""
        return [metric for metric in self.metrics if table_name in metric.tables_used]
    
    def export_schema_json(self) -> str:
        """Export complete schema as JSON for embedding generation"""
        schema_dict = {
            "tables": {name: {
                "description": table.description,
                "business_domain": table.business_domain,
                "columns": [{
                    "name": col.name,
                    "data_type": col.data_type.value,
                    "description": col.description,
                    "business_meaning": col.business_meaning,
                    "semantic_tags": col.semantic_tags,
                    "cardinality": col.cardinality,
                    "min_value": col.min_value,
                    "max_value": col.max_value,
                    "example_values": col.example_values
                } for col in table.columns]
            } for name, table in self.tables.items()},
            "relationships": [{
                "from_table": rel.from_table,
                "from_column": rel.from_column,
                "to_table": rel.to_table,
                "to_column": rel.to_column,
                "type": rel.relationship_type.value,
                "description": rel.description
            } for rel in self.relationships],
            "metrics": [{
                "name": metric.name,
                "description": metric.description,
                "calculation": metric.calculation,
                "tables_used": metric.tables_used,
                "columns_used": metric.columns_used,
                "business_question": metric.business_question,
                "metric_type": metric.metric_type
            } for metric in self.metrics]
        }
        return json.dumps(schema_dict, indent=2)

# Create the schema instance
schema = DatabaseSchema()

if __name__ == "__main__":
    # Print schema summary
    print("=== DATABASE SCHEMA SUMMARY ===")
    print(f"Tables: {len(schema.tables)}")
    for name, table in schema.tables.items():
        print(f"  {name}: {len(table.columns)} columns, ~{table.row_count_estimate:,} rows")
    
    print(f"\nRelationships: {len(schema.relationships)}")
    for rel in schema.relationships:
        print(f"  {rel.from_table}.{rel.from_column} -> {rel.to_table}.{rel.to_column}")
    
    print(f"\nBusiness Metrics: {len(schema.metrics)}")
    for metric in schema.metrics:
        print(f"  {metric.name}: {metric.metric_type}")





