from app.database.database import get_db
from app.services.product_service import ProductService


class AgentContextService:
    """Fetch information required to build agent prompts."""

    def get_order_context(self) -> dict:
        """Retrieve available products for the order agent."""

        db = next(get_db())

        try:
            products = ProductService(db).get_all_products()

            return {
                "products": [
                    {
                        "product_id": product.product_id,
                        "product_name": product.product_name,
                        "quantity_available": product.quantity_available,
                        "price": str(product.price),
                    }
                    for product in products
                ]
            }

        finally:
            db.close()
