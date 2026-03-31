from semantic_router import Route, SemanticRouter
from semantic_router.encoders import HuggingFaceEncoder

encoder = HuggingFaceEncoder(name="sentence-transformers/all-MiniLM-L6-v2")

faq = Route(
    name="faq",
    utterances=[
        "what is the return policy of the product?",
        "Do i get discount with HDFC credit card?",
        "how can i return the product?",
        "How can i track my order?",
        "what are the payment options?",
        "what is the refund policy?",
        "what is the warranty policy?",
        "how can i get a warranty?",
        "what is the return policy of the product?",
        "how can i return the product?",
        "how long does it take to process a refund of the products?",
    ],
)

product_support = Route(
    name="product_support",
    utterances=[
        "i want to buy nike shoes with 50% discount",
        "are there any shoes under 1000?",
        "do you have formal shoes in size 10?",
        "are there any puma shoes on sale?",
        "what is the price of puma running shoes?",
    ],
)

router = SemanticRouter(encoder=encoder)
router.add([faq, product_support])


if __name__ == "__main__":
    print(router(text="i want to buy nike shoes with 50% discount").name)
    print(router(text="how can i return the product?").name)
