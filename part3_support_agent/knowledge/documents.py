from dataclasses import dataclass

@dataclass(frozen=True)
class PolicyDocument:
    """
    A single policy document in the support knowledge base.
    """

    document_id: str
    title: str
    text: str


POLICY_DOCUMENTS = [
    PolicyDocument(
        document_id="return_apparel",
        title="Apparel Return Window",
        text=(
            "Apparel items can be returned within 7 days of delivery "
            "if the item is unused and has its original tags attached. "
            "The item must be in its original condition and packaging "
            "where applicable."
        ),
    ),

    PolicyDocument(
        document_id="return_footwear",
        title="Footwear Return Window",
        text=(
            "Footwear can be returned within 7 days of delivery "
            "if it has not been worn outdoors and remains in its "
            "original condition. Original packaging and tags should "
            "be retained for the return."
        ),
    ),

    PolicyDocument(
        document_id="return_electronics",
        title="Electronics Return Window",
        text=(
            "Eligible electronics can be returned within 10 days "
            "of delivery when the product is defective, damaged, "
            "or materially different from the ordered item. "
            "Serial numbers and included accessories must be intact."
        ),
    ),

    PolicyDocument(
        document_id="return_home",
        title="Home Product Return Window",
        text=(
            "Eligible home products can be returned within 10 days "
            "of delivery if they are unused and in resalable condition. "
            "Products damaged after delivery through customer use may "
            "not qualify for return."
        ),
    ),

    PolicyDocument(
        document_id="return_damaged",
        title="Damaged or Defective Items",
        text=(
            "A damaged or defective item should be reported through "
            "the order support flow as soon as possible after delivery. "
            "The support team may request photographs or other evidence "
            "before approving the return."
        ),
    ),

    PolicyDocument(
        document_id="return_wrong_item",
        title="Wrong Item Received",
        text=(
            "If the delivered item does not match the item ordered, "
            "the customer can raise a return request through the order "
            "support flow. The returned item should include the product "
            "and accessories received with the shipment."
        ),
    ),

    PolicyDocument(
        document_id="return_condition",
        title="Return Condition Requirements",
        text=(
            "Returned products must generally be unused and in the "
            "condition required by their category policy. Tags, "
            "accessories, manuals, and original packaging should be "
            "retained when applicable."
        ),
    ),

    PolicyDocument(
        document_id="cod_refund",
        title="Cash on Delivery Refund",
        text=(
            "For an approved Cash on Delivery return, the refund is "
            "processed after the returned item passes the applicable "
            "verification. Customers should expect the refund to reach "
            "their linked bank account within 5 to 7 business days "
            "after processing."
        ),
    ),

    PolicyDocument(
        document_id="prepaid_refund",
        title="Prepaid Order Refund",
        text=(
            "For an approved prepaid-order return, the refund is "
            "initiated after the returned item passes the applicable "
            "verification. The amount is normally credited back to "
            "the original payment method within 5 to 7 business days."
        ),
    ),

    PolicyDocument(
        document_id="delivery_standard",
        title="Standard Delivery SLA",
        text=(
            "Standard delivery usually takes 3 to 7 business days "
            "after the order is confirmed. The estimated delivery date "
            "shown for the order is the primary reference for the "
            "expected delivery timeline."
        ),
    ),

    PolicyDocument(
        document_id="delivery_delayed",
        title="Delayed Delivery",
        text=(
            "If an order passes its estimated delivery date, the customer "
            "can check the latest shipment status from the order page. "
            "A delivery delay does not automatically mean that the order "
            "has been cancelled."
        ),
    ),

    PolicyDocument(
        document_id="reverse_pickup",
        title="Reverse Pickup Eligibility",
        text=(
            "Reverse pickup is available for eligible return requests "
            "where pickup service is supported for the delivery address. "
            "The returned product must satisfy the applicable category "
            "and condition requirements."
        ),
    ),

    PolicyDocument(
        document_id="reverse_pickup_failed",
        title="Failed Reverse Pickup",
        text=(
            "If a scheduled reverse pickup cannot be completed, another "
            "pickup attempt may be arranged depending on serviceability. "
            "Customers should keep the eligible product ready with its "
            "required accessories and packaging."
        ),
    ),

    PolicyDocument(
        document_id="exchange",
        title="Exchange Eligibility",
        text=(
            "Exchange is available only for products and situations "
            "where the applicable category policy supports exchange. "
            "The replacement is subject to stock availability and the "
            "same required product-condition checks."
        ),
    ),

    PolicyDocument(
        document_id="non_returnable",
        title="Non-Returnable Products",
        text=(
            "Some product categories may be non-returnable because of "
            "hygiene, safety, personalization, or other product-specific "
            "restrictions. The return eligibility displayed on the order "
            "page takes precedence for the individual item."
        ),
    ),
]

def get_policy_documents() -> list[PolicyDocument]:
    """
    Return all policy documents in the knowledge base.
    """

    return POLICY_DOCUMENTS